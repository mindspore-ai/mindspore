"""Provide a PyTorch-compatible module proxy for MSAdapter."""

import sys
import types
import importlib
import importlib.metadata
import importlib.abc
import importlib.machinery
import re
from types import ModuleType


def _is_missing_module(fullname, error):
    """Return whether ``error`` reports ``fullname`` or one of its parents absent."""
    missing = error.name
    if not missing or sys.modules.get(missing) is not None:
        return False
    return missing == fullname or fullname.startswith(missing + ".")


class RedirectFinder(importlib.abc.MetaPathFinder):
    """Find imports that should resolve to an MSAdapter module."""

    def __init__(self, redirect_map):
        self.redirect_map = redirect_map

    def find_spec(self, fullname, path, target=None):
        """Return a proxy module spec for redirected imports."""
        del path, target
        for proxy_prefix, target_prefix in self.redirect_map.items():
            if fullname == proxy_prefix or fullname.startswith(proxy_prefix + "."):
                target_name = target_prefix + fullname[len(proxy_prefix):]
                try:
                    target_module = importlib.import_module(target_name)
                except ModuleNotFoundError as error:
                    if _is_missing_module(target_name, error):
                        return None
                    raise

                return importlib.machinery.ModuleSpec(
                    name=fullname,
                    loader=RedirectLoader(target_name),
                    is_package=hasattr(target_module, "__path__"),
                )
        return None


class RedirectLoader(importlib.abc.Loader):
    """Load module proxies that forward attributes to MSAdapter."""

    def __init__(self, target_name):
        self.target_name = target_name

    def create_module(self, spec):
        module = ModuleType(spec.name)
        module.__spec__ = spec
        module.__loader__ = self
        if spec.submodule_search_locations is not None:
            module.__path__ = list(spec.submodule_search_locations)
        module.__package__ = spec.parent
        return module

    def module_repr(self, module):
        """Return a concise representation for the proxied module."""
        return f"<module {module.__name__!r}>"

    def exec_module(self, module):
        """Install attribute forwarding on the module created for a proxy."""
        class ProxyModule(type(module)):
            """Forward module attributes to the corresponding MSAdapter module."""

            import functools

            target_name = self.target_name
            _proxy_target_name = self.target_name

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._proxy_target_name = self.target_name

            # Proxy modules live in sys.modules, so retain the existing lookup cache.
            @functools.lru_cache(maxsize=None)  # pylint: disable=method-cache-max-size-none
            def __getattr__(self, name):
                target_name = self.target_name
                try:
                    target_module = importlib.import_module(target_name)
                except ImportError as e:
                    raise AttributeError(f"Target module {target_name} could not be imported: {e}") from e
                except Exception as e:
                    raise e

                if hasattr(target_module, name):
                    return getattr(target_module, name)

                submodule_name = f"{target_name}.{name}"
                try:
                    return importlib.import_module(submodule_name)
                except ModuleNotFoundError as error:
                    if not _is_missing_module(submodule_name, error):
                        raise
                    raise AttributeError(
                        f"module {self.__name__!r} has no attribute {name!r}"
                    ) from None

            def __setattr__(self, name, value):
                try:
                    target_module = importlib.import_module(self.target_name)
                    if not hasattr(target_module, name):
                        return None
                except Exception as e:
                    raise e
                return super().__setattr__(name, value)

            def __reduce__(self):
                """
                Returns the information needed to reconstruct the object during serialization
                return tuple：(callable, args, state, listitems, dictitems)
                """
                try:
                    importlib.import_module(self.target_name)
                    return (self._proxy_reconstruct,
                            (self.__class__.__name__, self.__name__, self.target_name),
                            self.__dict__.copy())
                except ImportError:
                    return (self._proxy_reconstruct,
                            (self.__class__.__name__, self.__name__, self.target_name),
                            self.__dict__.copy())

            def __reduce_ex__(self, protocol):
                """Supports multiple serialization protocols"""
                return self.__reduce__()

            @staticmethod
            def _proxy_reconstruct(class_name, module_name, target_name):
                """
                Reconstructs proxy modules during deserialization
                """
                try:
                    importlib.import_module(target_name)
                except ImportError:
                    pass

                spec = importlib.machinery.ModuleSpec(module_name, RedirectLoader(target_name))
                new_module = ModuleType(module_name)
                new_module.__spec__ = spec
                new_module.__name__ = module_name
                new_module.__loader__ = RedirectLoader(target_name)

                proxy_class = type(class_name, (type(new_module),), {
                    'target_name': target_name,
                    '_proxy_target_name': target_name,
                    '__getattr__': ProxyModule.__getattr__,
                    '__setattr__': ProxyModule.__setattr__,
                    '__reduce__': ProxyModule.__reduce__,
                    '__reduce_ex__': ProxyModule.__reduce_ex__,
                    '_proxy_reconstruct': ProxyModule._proxy_reconstruct
                })

                new_module.__class__ = proxy_class
                return new_module

        module.__class__ = ProxyModule


REDIRECT_MAP = {
    "torch": "msadapter",
}

TORCH_COMPATIBILITY_VERSION = "2.6.0+msadapter"
_METADATA_PATCH_MARKER = "msadapter_torch_metadata_patch"


def _normalize_distribution_name(name):
    """Normalize a distribution name using Python package-name conventions."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_torch_distribution(distribution):
    """Return whether a distribution represents PyTorch."""
    name = getattr(distribution, "name", None)
    if name is None:
        name = distribution.metadata.get("Name", "")
    return _normalize_distribution_name(name) == "torch"


def _torch_distribution():
    """Create the virtual torch distribution exposed by MSAdapter."""
    return types.SimpleNamespace(
        name="torch",
        version=TORCH_COMPATIBILITY_VERSION,
        metadata={"Name": "torch", "Version": TORCH_COMPATIBILITY_VERSION},
        files=[],
        locate_file=lambda path: None,
        _normalized_name="torch",
        entry_points=[],
        read_text=lambda file_name: (
            f"Name: torch\nVersion: {TORCH_COMPATIBILITY_VERSION}"
            if file_name == "METADATA"
            else "torch\n" if file_name == "top_level.txt" else None
        ),
    )


def enable_torch_proxy():
    """Enable the Torch import and package-metadata compatibility proxy."""
    redirect_finders = [
        finder for finder in sys.meta_path
        if type(finder) is RedirectFinder and finder.redirect_map == REDIRECT_MAP  # pylint: disable=unidiomatic-typecheck
    ]
    for finder in redirect_finders:
        sys.meta_path.remove(finder)
    sys.meta_path.insert(0, redirect_finders[0] if redirect_finders else RedirectFinder(REDIRECT_MAP))
    import torch
    torch.__version__ = TORCH_COMPATIBILITY_VERSION
    setup_metadata_patch()


def setup_metadata_patch():
    """fix importlib.metadata can not found torch"""
    distribution_hook = importlib.metadata.distribution
    distributions_hook = importlib.metadata.distributions
    if (getattr(distribution_hook, _METADATA_PATCH_MARKER, False) and
            getattr(distributions_hook, _METADATA_PATCH_MARKER, False)):
        return

    orig_distribution = getattr(distribution_hook, "msadapter_original", distribution_hook)
    orig_distributions = getattr(distributions_hook, "msadapter_original", distributions_hook)

    def patched_distribution(dist_name):
        if _normalize_distribution_name(dist_name) == "torch":
            return _torch_distribution()
        return orig_distribution(dist_name)

    def patched_distributions(**kwargs):
        distribution_name = kwargs.get("name")
        context = kwargs.get("context")
        if distribution_name is None and context is not None:
            distribution_name = getattr(context, "name", None)
        dists = [dist for dist in orig_distributions(**kwargs) if not _is_torch_distribution(dist)]
        if distribution_name is None or _normalize_distribution_name(distribution_name) == "torch":
            dists.append(_torch_distribution())
        return dists

    patched_distribution.msadapter_original = orig_distribution
    patched_distribution.msadapter_torch_metadata_patch = True
    patched_distributions.msadapter_original = orig_distributions
    patched_distributions.msadapter_torch_metadata_patch = True
    importlib.metadata.distribution = patched_distribution
    importlib.metadata.distributions = patched_distributions
