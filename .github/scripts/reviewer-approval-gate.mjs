// Copyright 2026 Huawei Technologies Co., Ltd
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluate_labels, STATUS_CONTEXT, TTL_MS } from './ci-label-expiry.mjs';

// Keep the existing required status context so the active Rulesets continue to enforce this check.
export const CHECK_CONTEXT = 'all-reviewers-approved';
export const POLICY_PATH = '.github/reviewer-approval-policy.json';
const ACTIONS_APP_ID = 15368;
const DECISION_STATES = new Set(['APPROVED', 'CHANGES_REQUESTED', 'DISMISSED']);

/** Validate the trusted policy before accepting any approvals. */
export function validate_policy(policy, repository) {
  if (policy.repository !== repository) {
    throw new Error('The review policy belongs to a different repository.');
  }
  if (!Array.isArray(policy.base_branches) || !policy.base_branches.length ||
      policy.base_branches.some(branch => typeof branch !== 'string' || !branch.trim())) {
    throw new Error('base_branches must contain explicit target branch names.');
  }
  if ('reviewers' in policy || 'committers' in policy) {
    throw new Error('Reviewers come from each PR, not a fixed roster in the policy.');
  }
  if (typeof policy.auto_merge !== 'boolean') {
    throw new Error('auto_merge must be a boolean.');
  }
  return policy;
}

/** Match a pull request's base branch against the policy; "*" covers every branch. */
export function is_enforced_branch(policy, branch) {
  return policy.base_branches.includes('*') || policy.base_branches.includes(branch);
}

/** Evaluate the existing reviewer set against the current PR head. */
export function evaluate_reviews(pull, reviews) {
  const author = pull.user.login.toLowerCase();
  const requested = new Set((pull.requested_reviewers ?? []).map(user => user.login.toLowerCase()));
  const reviewer_map = new Map((pull.requested_reviewers ?? []).map(user => [user.login.toLowerCase(), user.login]));
  const latest = new Map();
  // Requested reviewers disappear from requested_reviewers after submitting a
  // review. Include submitted reviewers to reconstruct the PR sidebar roster.
  for (const review of reviews) {
    if (review.user?.login && review.submitted_at) {
      reviewer_map.set(review.user.login.toLowerCase(), review.user.login);
    }
  }
  reviewer_map.delete(author);
  const reviewers = [...reviewer_map.values()];
  const pending_teams = (pull.requested_teams ?? []).map(team => team.slug);
  // Comments and unsubmitted reviews do not replace a submitted decision.
  // A dismissed decision does replace it; an older approval must not revive.
  for (const review of [...reviews].sort((left, right) => left.id - right.id)) {
    if (review.user?.login && review.submitted_at && DECISION_STATES.has(review.state)) {
      latest.set(review.user.login.toLowerCase(), review);
    }
  }
  const missing = reviewers.filter(login => {
    const review = latest.get(login.toLowerCase());
    return requested.has(login.toLowerCase()) || review?.state !== 'APPROVED' ||
      review.commit_id !== pull.head.sha;
  });
  const changes_requested_by = [...latest.values()]
    .filter(review => review.user.login.toLowerCase() !== author && review.state === 'CHANGES_REQUESTED')
    .map(review => review.user.login);
  const approval_count = reviewers.length - missing.length;
  const approval_threshold = reviewers.length >= 2 ? 2 : 1;
  return {
    number: pull.number,
    sha: pull.head.sha,
    reviewers,
    missing,
    approval_count,
    approval_threshold,
    changes_requested_by,
    pending_teams,
    ready: pull.state === 'open' && !pull.draft && approval_count >= approval_threshold &&
      changes_requested_by.length === 0 && pending_teams.length === 0,
  };
}

/** Keep automatic merges behind enforced GitHub rules, including stale review dismissal. */
export function permits_auto_merge(rules) {
  const has_gate = [CHECK_CONTEXT, STATUS_CONTEXT].every(context =>
    rules.some(rule => rule.type === 'required_status_checks' &&
      rule.parameters.required_status_checks.some(check =>
        check.context === context && check.integration_id === ACTIONS_APP_ID)));
  const has_reviews = rules.some(rule => rule.type === 'pull_request' &&
    rule.parameters.dismiss_stale_reviews_on_push && rule.parameters.required_approving_review_count >= 1);
  return has_gate && has_reviews && !rules.some(rule => rule.type === 'merge_queue');
}

/** Small GitHub CLI adapter; arguments and JSON input never pass through a shell. */
export class GitHubClient {
  constructor(repository, run = execFileSync) {
    if (!/^[a-z\d_.-]+\/[a-z\d_.-]+$/i.test(repository)) {
      throw new Error('GH_REPO must be an owner/repository name.');
    }
    this.repository = repository;
    this.root = `repos/${repository}`;
    this.run = run;
  }

  api(path, { method = 'GET', body, paginate = false } = {}) {
    const endpoint = path ? `${this.root}/${path}` : this.root;
    const args = ['api', '--hostname', 'github.com', '--method', method, endpoint];
    if (paginate) args.push('--paginate', '--slurp');
    if (body) args.push('--input', '-');
    const output = this.run('gh', args, {
      encoding: 'utf8',
      input: body ? JSON.stringify(body) : undefined,
      maxBuffer: 32 * 1024 * 1024,
      timeout: 60000,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const result = JSON.parse(output);
    return paginate ? result.flat() : result;
  }

  list_pulls() {
    return this.api('pulls?state=open&per_page=100', { paginate: true });
  }

  get_pull(number) {
    return this.api(`pulls/${number}`);
  }

  pulls_for_commit(sha) {
    return this.api(`commits/${encodeURIComponent(sha)}/pulls?per_page=100`, { paginate: true });
  }

  // Commit associations may silently omit open siblings. Before success,
  // independently verify membership with just PR numbers and head OIDs.
  open_heads(sha) {
    const [owner, name] = this.repository.split('/');
    const query = `query($owner:String!, $name:String!, $endCursor:String) {
      repository(owner:$owner,name:$name) {
        pullRequests(states:[OPEN],first:100,after:$endCursor) {
          totalCount nodes { number headRefOid } pageInfo { hasNextPage endCursor }
        }
      }
    }`;
    const pages = JSON.parse(this.run('gh', ['api', 'graphql', '--hostname', 'github.com',
      '--paginate', '--slurp', '-f', 'query=' + query, '-f', 'owner=' + owner, '-f', 'name=' + name],
    { encoding: 'utf8', timeout: 60000, maxBuffer: 32 * 1024 * 1024 }));
    const heads = new Map();
    const count = pages[0].data.repository.pullRequests.totalCount;
    for (const [index, page] of pages.entries()) {
      const connection = page.data.repository.pullRequests;
      if (page.errors?.length || connection.totalCount !== count ||
          connection.pageInfo.hasNextPage !== (index < pages.length - 1)) throw new Error('Incomplete PR index');
      for (const { number, headRefOid } of connection.nodes) {
        if (!Number.isSafeInteger(number) || !headRefOid) throw new Error('Invalid PR index');
        heads.set(number, headRefOid);
      }
    }
    if (heads.size !== count) throw new Error('PR index changed during pagination');
    return [...heads].filter(([, oid]) => oid === sha).map(([number]) => this.get_pull(number));
  }

  get_reviews(number) {
    return this.api(`pulls/${number}/reviews?per_page=100`, { paginate: true });
  }

  get_label_events(number) {
    return this.api(`issues/${number}/events?per_page=100`, { paginate: true });
  }

  latest_status(sha) {
    return this.api(`commits/${sha}/statuses?per_page=100`, { paginate: true })
      .find(status => status.context === CHECK_CONTEXT);
  }

  publish(sha, state, description, target_url) {
    return this.api(`statuses/${sha}`, {
      method: 'POST',
      body: { state, description: description.slice(0, 140), context: CHECK_CONTEXT, target_url },
    });
  }

  enable_auto_merge(pull) {
    this.run('gh', ['pr', 'merge', String(pull.number), '--repo', this.repository,
      '--auto', '--merge', '--match-head-commit', pull.head.sha], {
      encoding: 'utf8', timeout: 60000, stdio: ['pipe', 'pipe', 'pipe'],
    });
  }
}

/** Return the Git blob identity of the policy read from the trusted checkout. */
export function policy_blob_sha(source) {
  return createHash('sha1').update(`blob ${Buffer.byteLength(source)}\0`).update(source).digest('hex');
}

function policy_is_current(client, expected_sha, default_branch) {
  return client.api(`contents/${POLICY_PATH}?ref=${encodeURIComponent(default_branch)}`).sha === expected_sha;
}

function same_snapshot(before, after) {
  return before.head.sha === after.head.sha && before.base.ref === after.base.ref &&
    before.base.sha === after.base.sha && before.user.login === after.user.login;
}

function same_review_requests(before, after) {
  const users = pull => (pull.requested_reviewers ?? [])
    .map(user => `${user.login.toLowerCase()}:${user.type ?? ''}`).sort();
  const teams = pull => (pull.requested_teams ?? []).map(team => team.slug.toLowerCase()).sort();
  return before.state === after.state && before.draft === after.draft &&
    JSON.stringify(users(before)) === JSON.stringify(users(after)) &&
    JSON.stringify(teams(before)) === JSON.stringify(teams(after));
}

function ci_expiration(client, pull, now) {
  const current = client.api(`pulls/${pull.number}`);
  if (!same_snapshot(pull, current) || !same_review_requests(pull, current)) {
    throw new Error('The PR changed before the CI validity check; retry with fresh state.');
  }
  const labels = evaluate_labels(current, client.get_label_events(pull.number), now());
  return Math.max(0, ...labels.map(label => Date.parse(label.added_at) + TTL_MS));
}

export function event_scope(name, event) {
  if (name === 'pull_request_target') {
    const number = event.pull_request?.number;
    if (!Number.isSafeInteger(number) || number <= 0) throw new Error('Missing PR number');
    return { only_pr: number };
  }
  if (name === 'workflow_run') {
    const sha = event.workflow_run?.head_sha;
    if (!/^[a-f0-9]{40}$/i.test(sha ?? '')) throw new Error('Missing workflow head; defer to scheduled reconciliation');
    return { only_sha: sha };
  }
  if (name && !['schedule', 'push', 'workflow_dispatch'].includes(name)) throw new Error('Unexpected event');
  return {};
}

/** Reconcile live API state. Dry runs never publish checks or enable merging. */
export function reconcile(client, policy, options = {}) {
  const { write = false, policy_sha, target_url, only_pr, only_sha, now = Date.now } = options;
  if (write && (only_pr || only_sha) && !policy_sha) throw new Error('Targeted write requires trusted policy fingerprint');
  validate_policy(policy, client.repository);
  const trigger = only_pr ? client.get_pull(only_pr) : null;
  const target = trigger ? trigger.head.sha : only_sha;
  if ((only_pr || only_sha) && !target) throw new Error('Missing target SHA');
  const groups = new Map();
  if (target) {
    groups.set(target, []);
  } else {
    for (const pull of client.list_pulls()) {
      if (!is_enforced_branch(policy, pull.base.ref)) continue;
      if (!groups.has(pull.head.sha)) groups.set(pull.head.sha, []);
      groups.get(pull.head.sha).push(pull);
    }
  }
  let repository;
  const branch_rules = new Map();
  const reports = [];
  let errors = 0;
  for (const [sha, group] of groups) {
    let previous;
    try {
      if (target) {
        const candidates = new Map();
        for (const pull of client.pulls_for_commit(sha)) {
          if (pull.state === 'open' && pull.head.sha === sha && is_enforced_branch(policy, pull.base.ref)) candidates.set(pull.number, pull);
        }
        if (trigger?.state === 'open' && is_enforced_branch(policy, trigger.base.ref)) candidates.set(only_pr, trigger);
        group.push(...candidates.values());
        if (!group.length) {
          if (!trigger) throw new Error('Cannot resolve workflow SHA; defer to scheduled reconciliation');
          continue;
        }
      }
      if (write) {
        repository ??= client.api('');
        previous = client.latest_status(sha);
        if (!previous || previous.state === 'success') previous = client.publish(sha, 'pending', 'Rechecking current reviewer approvals.', target_url);
      }
      let results = group.map(pull => evaluate_reviews(pull, client.get_reviews(pull.number)));
      if (write && results.every(result => result.ready)) {
        // Check again before publishing success: a push, retarget, draft change,
        // review dismissal or policy change may have happened during API reads.
        const fresh = group.map(pull => client.api(`pulls/${pull.number}`));
        results = fresh.map(pull => evaluate_reviews(pull, client.get_reviews(pull.number)));
        const sharing = (target ? client.open_heads(sha) : client.list_pulls()).filter(pull =>
          pull.state === 'open' && is_enforced_branch(policy, pull.base.ref) && pull.head.sha === sha);
        const sharing_by_number = new Map(sharing.map(pull => [pull.number, pull]));
        if (!fresh.every((pull, index) => same_snapshot(group[index], pull)) ||
            sharing.length !== group.length || sharing.some(pull => !group.some(old => old.number === pull.number)) ||
            !fresh.every(pull => {
              const current = sharing_by_number.get(pull.number);
              return current && same_snapshot(pull, current) && same_review_requests(pull, current);
            }) ||
            !policy_is_current(client, policy_sha, repository.default_branch)) {
          throw new Error('The PR or trusted policy changed during evaluation; retry with fresh state.');
        }
      }
      const reviews_ready = results.every(result => result.ready);
      if (reviews_ready) {
        const expirations = group.map(pull => ci_expiration(client, pull, now));
        const checked_at = now();
        results = results.map((result, index) => ({ ...result,
          ci_valid: checked_at < expirations[index], ready: checked_at < expirations[index] }));
      }
      const ready = results.every(result => result.ready);
      const state = ready ? 'success' : 'pending';
      const description = ready ? 'Approval quorum met and CI labels are fresh for the current commit.' :
        reviews_ready ? 'Waiting for fresh CI pass labels before allowing auto-merge.' :
          'Waiting for the approval quorum or blocking review requirements.';
      if (write && (previous?.state !== state || previous?.description !== description)) {
        client.publish(sha, state, description, target_url);
      }
      reports.push(...results);
      // Status contexts are commit-scoped. Shared heads must satisfy every PR
      // using that SHA, even when their authors (and exemptions) differ.
      if (write && ready && policy.auto_merge && repository.allow_auto_merge) {
        for (const pull of group) {
          if (!branch_rules.has(pull.base.ref)) {
            branch_rules.set(pull.base.ref, client.api(
              `rules/branches/${encodeURIComponent(pull.base.ref)}?per_page=100`, { paginate: true }));
          }
          if (permits_auto_merge(branch_rules.get(pull.base.ref)) && !pull.auto_merge) {
            // Enabling auto-merge may merge immediately. Recheck after rule reads;
            // already enabled PRs are guarded before publishing success above.
            const expirations = group.map(value => ci_expiration(client, value, now));
            if (expirations.some(expires_at => now() >= expires_at)) {
              throw new Error('CI pass labels expired before enabling auto-merge; run CI again.');
            }
            client.enable_auto_merge(pull);
          }
        }
      }
    } catch (error) {
      errors += 1;
      if (write) {
        // Fail closed, including when a prior successful check existed.
        try {
          client.publish(sha, 'error', 'Unable to verify approvals or CI validity; see the gate workflow log.', target_url);
        } catch (publish_error) {
          console.error(`Could not invalidate ${sha}: ${publish_error.message}`);
        }
      }
      console.error(`PR ${group.map(pull => `#${pull.number}`).join(', ')}: ${error.message}`);
    }
  }
  return { reports, errors };
}

function main() {
  const args = process.argv.slice(2);
  if (args.some((arg, index) => !['--write', '--dry-run', '--pr'].includes(arg) && args[index - 1] !== '--pr')) {
    throw new Error('Usage: node reviewer-approval-gate.mjs [--dry-run | --write] [--pr NUMBER]');
  }
  if (args.includes('--write') && args.includes('--dry-run')) throw new Error('Choose write or dry-run.');
  const write = args.includes('--write');
  const name = process.env.GITHUB_EVENT_NAME;
  const scope = args.includes('--pr') ? { only_pr: Number(args[args.indexOf('--pr') + 1]) } :
    write && name ? event_scope(name, JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH, 'utf8'))) : {};
  const { only_pr, only_sha } = scope;
  if (only_pr !== undefined && (!Number.isSafeInteger(only_pr) || only_pr <= 0)) {
    throw new Error('--pr requires a positive PR number.');
  }
  const client = new GitHubClient(process.env.GH_REPO ?? 'mindspore-ai/mindspore');
  let source;
  let policy;
  try {
    source = readFileSync(POLICY_PATH, 'utf8');
    policy = validate_policy(JSON.parse(source), client.repository);
  } catch (error) {
    if (write) {
      if (only_sha) {
        client.publish(only_sha, 'error', 'Invalid trusted reviewer policy; see the workflow log.');
      } else if (only_pr) {
        const pull = client.get_pull(only_pr);
        if (pull.state === 'open') {
          client.publish(pull.head.sha, 'error', 'Invalid trusted reviewer policy; see the workflow log.');
        }
      } else {
        for (const sha of new Set(client.list_pulls().map(pull => pull.head.sha))) {
          client.publish(sha, 'error', 'Invalid trusted reviewer policy; see the workflow log.');
        }
      }
    }
    throw error;
  }
  const target_url = process.env.GITHUB_RUN_ID ?
    `https://github.com/${client.repository}/actions/runs/${process.env.GITHUB_RUN_ID}` : undefined;
  const result = reconcile(client, policy, { write, ...scope, target_url, policy_sha: policy_blob_sha(source) });
  const lines = result.reports.map(report =>
    `PR #${report.number}: ${report.ready ? 'approved' : 'waiting'}; ` +
    `approvals: ${report.approval_count}/${report.approval_threshold}; ` +
    `CI labels: ${report.ci_valid === undefined ? 'not checked' : report.ci_valid ? 'fresh' : 'expired or missing'}; ` +
    `pending reviewers: ${report.missing.join(', ') || '(none)'}; ` +
    `changes requested by: ${report.changes_requested_by.join(', ') || '(none)'}; ` +
    `pending teams: ${report.pending_teams.join(', ') || '(none)'}; head: ${report.sha}`);
  console.log(`${write ? 'Live reconciliation' : 'Read-only evaluation'}\n${lines.join('\n')}`);
  if (process.env.GITHUB_STEP_SUMMARY) {
    appendFileSync(process.env.GITHUB_STEP_SUMMARY,
      `## Reviewer approval gate\n\n${lines.map(line => `- ${line}`).join('\n')}\n\nErrors: ${result.errors}\n`);
  }
  if (result.errors) process.exitCode = 1;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
