

class profile:

    def __init__(
        self,
        enabled=True,
        *,
        use_cuda=False,  # Deprecated
        use_device=None,
        record_shapes=False,
        with_flops=False,
        profile_memory=False,
        with_stack=False,
        with_modules=False,
        use_kineto=False,
        use_cpu=True,
        experimental_config=None,
        acc_events=False,
        custom_trace_id_callback=None,
    ):
        pass

    def default_trace_id(self):
        pass

    def create_trace_id(self):
        pass

    def config(self, create_trace_id=False):
        # only need to generate new trace id upon prepare trace not start trace
        pass

    def __enter__(self):
        pass

    def _prepare_trace(self):
        pass

    def _start_trace(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def __repr__(self):
        pass

    def __str__(self):
        pass

    def _ensure_function_events(self):
        pass

    @property
    def function_events(self):
        pass

    def table(
        self,
        sort_by=None,
        row_limit=100,
        max_src_column_width=75,
        max_name_column_width=55,
        max_shapes_column_width=80,
        header=None,
        top_level_events_only=False,
    ):
        pass

    def export_chrome_trace(self, path):
        pass

    def export_stacks(self, path: str, metric: str = "self_cpu_time_total"):
        pass

    def toggle_collection_dynamic(
        self, enabled, activities
        ):
        pass

    def key_averages(
        self,
        group_by_input_shape=False,
        group_by_stack_n=0,
        group_by_overload_name=False,
    ):
        pass

    def total_average(self):
        pass

    @property
    def self_cpu_time_total(self):
        pass

    def _parse_kineto_results(self, result):
        pass

class record_function:
    pass
