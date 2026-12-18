
import warnings


class SummaryWriter:
    _warned_methods = set()

    def __init__(self, log_dir=None, comment='', purge_step=None, max_queue=10,
                 flush_secs=120, filename_suffix='', write_to_disk=True, **kwargs):
        self.log_dir = log_dir
        self._closed = False
        self._warn_noop("__init__")

    def _warn_noop(self, method_name):
        if method_name in self._warned_methods:
            return
        warnings.warn(
            f"msadapter.utils.tensorboard.SummaryWriter.{method_name}() is a no-op placeholder; "
            f"TensorBoard events will not be written.",
            UserWarning,
            stacklevel=2,
        )
        self._warned_methods.add(method_name)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False,
                   double_precision=False):
        self._warn_noop("add_scalar")

    def add_scalars(self, main_tag, tag_scalar_dict, global_step=None, walltime=None):
        self._warn_noop("add_scalars")

    def add_histogram(self, tag, values, global_step=None, bins='tensorflow', walltime=None,
                      max_bins=None):
        self._warn_noop("add_histogram")
        
    def add_image(self, tag, img_tensor, global_step=None, walltime=None, dataformats='CHW'):
        self._warn_noop("add_image")

    def add_images(self, tag, img_tensor, global_step=None, walltime=None, dataformats='NCHW'):
        self._warn_noop("add_images")

    def add_figure(self, tag, figure, global_step=None, close=True, walltime=None):
        self._warn_noop("add_figure")

    def add_video(self, tag, vid_tensor, global_step=None, fps=4, walltime=None):
        self._warn_noop("add_video")

    def add_audio(self, tag, snd_tensor, global_step=None, sample_rate=44100, walltime=None):
        self._warn_noop("add_audio")

    def add_text(self, tag, text_string, global_step=None, walltime=None):
        self._warn_noop("add_text")

    def add_graph(self, model, input_to_model=None, verbose=False, use_strict_trace=True):
        self._warn_noop("add_graph")

    def add_embedding(self, mat, metadata=None, label_img=None, global_step=None, tag='default',
                      metadata_header=None):
        self._warn_noop("add_embedding")

    def add_pr_curve(self, tag, labels, predictions, global_step=None, num_thresholds=127,
                     weights=None, walltime=None):
        self._warn_noop("add_pr_curve")

    def add_custom_scalars(self, layout):
        self._warn_noop("add_custom_scalars")

    def add_custom_scalars_marginchart(self, tags, category='default', title='untitled'):
        self._warn_noop("add_custom_scalars_marginchart")

    def add_custom_scalars_multilinechart(self, tags, category='default', title='untitled'):
        self._warn_noop("add_custom_scalars_multilinechart")

    def add_hparams(self, hparam_dict, metric_dict, hparam_domain_discrete=None, run_name=None,
                    global_step=None):
        self._warn_noop("add_hparams")

    def flush(self):
        self._warn_noop("flush")

    def close(self):
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def get_logdir(self):
        return self.log_dir

    def _check_closing(self):
        self._warn_noop("_check_closing")


__all__ = ['SummaryWriter']
