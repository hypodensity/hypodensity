"""Dash app: compare two run_rncct run folders, aggregate and per-case."""

from pathlib import Path

from dash import Dash, Input, Output, State, dcc, html

from rncct_compare.layouts import Run, discover_runs, shared_case_ids
from rncct_compare.metrics import AGGREGATE_METRICS, METRICS_BY_ID
from rncct_compare.plotting import default_scatter
from rncct_compare.rendering import image_to_data_uri, nifti_slice_count
from rncct_compare.views import CASE_VIEWS, VIEWS_BY_ID


def _run_label(run: Run) -> str:
    layout = run.layout.name if run.layout else "unknown"
    return f"{run.name}  [{layout}, {len(run.case_ids)} cases]"


def _chip(text: str, kind: str = "") -> html.Span:
    return html.Span(text, className=f"chip {kind}".strip())


def _run_info(run: Run | None) -> list:
    if run is None:
        return []
    version = run.version
    chips = [
        _chip(run.layout.name if run.layout else "unknown layout", "chip-layout"),
        _chip(f"{len(run.case_ids)} cases"),
        _chip("timings" if run.has_timings else "no timings"),
    ]
    if version.git_sha:
        chips.append(_chip(version.git_sha, "chip-mono"))
    if version.dirty_date:
        chips.append(
            _chip(f"uncommitted · {version.dirty_date.isoformat()}", "chip-warn")
        )
    return chips


def _run_picker(letter: str) -> html.Div:
    key = letter.lower()
    return html.Div(
        className=f"run-picker run-picker-{key}",
        children=[
            html.Div(
                className="run-picker-row",
                children=[
                    html.Span(letter, className=f"run-letter run-letter-{key}"),
                    dcc.Dropdown(
                        id=f"run-{key}-dropdown",
                        placeholder=f"Select run {letter}",
                        className="run-dropdown",
                        maxHeight=_DROPDOWN_LIST_HEIGHT,
                    ),
                ],
            ),
            html.Div(id=f"run-{key}-info", className="run-info"),
        ],
    )


# Height (px) of an open run/metric dropdown's option list (Dash default: 200).
_DROPDOWN_LIST_HEIGHT = 640


def _list_panel(label: str, list_id: str, class_name: str, **kwargs) -> html.Div:
    """A titled, scrollable single-choice list (always open, unlike a dropdown)."""
    return html.Div(
        className=f"list-panel {class_name}",
        children=[
            html.Div(label, className="field-label list-panel-title"),
            dcc.RadioItems(
                id=list_id,
                className="list-panel-items",
                **kwargs,
            ),
        ],
    )


def _field(label: str, control, class_name: str = "") -> html.Div:
    return html.Div(
        className=f"field {class_name}".strip(),
        children=[html.Label(label, className="field-label"), control],
    )


_KEY_HINTS = [
    ("Space", "switch run"),
    ("↑ / ↓", "view (★ only if any)"),
    ("Ctrl+click", "★ view"),
    ("scroll", "zoom"),
    ("drag", "pan"),
    ("0", "fit"),
    ("+ / −", "zoom"),
]


def _options(items, enabled, why_disabled: str) -> list[dict]:
    return [
        {
            "label": item.label if ok else f"{item.label}  ({why_disabled})",
            "value": item.id,
            "disabled": not ok,
        }
        for item, ok in zip(items, enabled, strict=True)
    ]


def _keep_or_first_enabled(current, options: list[dict]):
    enabled = [o["value"] for o in options if not o["disabled"]]
    if current in enabled:
        return current
    return enabled[0] if enabled else None


def create_app(base_dir: str) -> Dash:
    app = Dash(__name__, title="rNCCT run comparison")

    # Run folders are scanned on start and on "Refresh runs"; callbacks look
    # runs up here instead of re-listing the NAS on every interaction.
    runs: dict[str, Run] = {}

    def rescan() -> None:
        runs.clear()
        runs.update({run.name: run for run in discover_runs(base_dir)})

    def get_run(name: str | None) -> Run | None:
        if not name:
            return None
        if name not in runs:
            path = Path(base_dir) / name
            if not path.is_dir():
                return None
            runs[name] = Run.load(path)
        return runs[name]

    rescan()

    app.layout = html.Div(
        className="app",
        children=[
            html.Header(
                className="app-header",
                children=[
                    html.Div(
                        className="brand",
                        children=[
                            html.Span("rNCCT", className="brand-mark"),
                            html.Span("Run comparison", className="brand-title"),
                        ],
                    ),
                    _run_picker("A"),
                    _run_picker("B"),
                    html.Button(
                        "↻ Refresh",
                        id="refresh-button",
                        n_clicks=0,
                        className="btn btn-ghost",
                        title="Rescan the run folders",
                    ),
                ],
            ),
            dcc.Store(id="selected-case-store"),
            dcc.Tabs(
                id="tabs",
                value="tab-aggregate",
                className="app-tabs",
                parent_className="app-tabs-parent",
                children=[
                    dcc.Tab(
                        label="Aggregate",
                        value="tab-aggregate",
                        className="app-tab",
                        selected_className="app-tab--selected",
                    ),
                    dcc.Tab(
                        label="Case detail",
                        value="tab-case",
                        className="app-tab",
                        selected_className="app-tab--selected",
                    ),
                ],
            ),
            html.Main(
                className="app-main",
                children=[
                    html.Section(
                        id="tab-aggregate-content",
                        className="panel",
                        children=[
                            html.Div(
                                className="toolbar",
                                children=[
                                    _field(
                                        "Metric",
                                        dcc.Dropdown(
                                            id="metric-dropdown",
                                            value=AGGREGATE_METRICS[0].id,
                                            maxHeight=_DROPDOWN_LIST_HEIGHT,
                                            clearable=False,
                                        ),
                                        "field-wide",
                                    ),
                                    html.Span(
                                        "Click a point to open that case",
                                        className="hint",
                                    ),
                                ],
                            ),
                            dcc.Graph(
                                id="aggregate-graph",
                                className="aggregate-graph",
                                config={
                                    "displaylogo": False,
                                    "scrollZoom": True,
                                    "doubleClick": "reset",
                                },
                                responsive=True,
                                # inline: dcc.Graph's own inline height would
                                # override a stylesheet height
                                style={
                                    "height": "calc(100vh - var(--header-h) - 190px)",
                                    "minHeight": "480px",
                                },
                            ),
                        ],
                    ),
                    html.Section(
                        id="tab-case-content",
                        className="panel",
                        children=[
                            html.Div(
                                className="toolbar",
                                children=[
                                    dcc.Store(id="toggle-run-store", data="a"),
                                    html.Button(
                                        id="toggle-run-button",
                                        n_clicks=0,
                                        className="ab-toggle",
                                        title="Switch run (Space)",
                                        children=[
                                            html.Span("A", id="ab-seg-a"),
                                            html.Span("B", id="ab-seg-b"),
                                        ],
                                    ),
                                    html.Div(
                                        className="key-hints",
                                        children=[
                                            html.Span(
                                                [html.Kbd(key), " " + action],
                                                className="key-hint",
                                            )
                                            for key, action in _KEY_HINTS
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                id="slice-slider-container",
                                className="slice-row",
                                style={"display": "none"},
                                children=[
                                    html.Span("Slice", className="field-label"),
                                    html.Div(
                                        dcc.Slider(id="slice-slider", step=1),
                                        className="slice-slider",
                                    ),
                                ],
                            ),
                            html.Div(
                                className="case-body",
                                children=[
                                    html.Aside(
                                        className="case-sidebar",
                                        children=[
                                            dcc.Store(id="case-sidebar-scroll"),
                                            _list_panel(
                                                "Case", "case-list", "list-panel-cases"
                                            ),
                                            _list_panel(
                                                "View",
                                                "view-list",
                                                "list-panel-views",
                                                value=CASE_VIEWS[0].id,
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        id="case-viewport",
                                        children=[
                                            html.Div(
                                                id="case-stage",
                                                children=[
                                                    html.Img(id="case-image-a", alt=""),
                                                    html.Img(id="case-image-b", alt=""),
                                                ],
                                            ),
                                            html.Div(id="viewer-badge"),
                                            html.Div(id="viewer-zoom"),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )

    @app.callback(
        Output("run-a-dropdown", "options"),
        Output("run-b-dropdown", "options"),
        Input("refresh-button", "n_clicks"),
    )
    def update_run_options(n_clicks):
        if n_clicks:
            rescan()
        options = [{"label": _run_label(r), "value": r.name} for r in runs.values()]
        return options, options

    @app.callback(
        Output("run-a-info", "children"),
        Output("run-b-info", "children"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
    )
    def update_run_info(run_a, run_b):
        return _run_info(get_run(run_a)), _run_info(get_run(run_b))

    @app.callback(
        Output("tab-aggregate-content", "style"),
        Output("tab-case-content", "style"),
        Input("tabs", "value"),
    )
    def toggle_tabs(tab_value):
        if tab_value == "tab-aggregate":
            return {}, {"display": "none"}
        return {"display": "none"}, {}

    @app.callback(
        Output("metric-dropdown", "options"),
        Output("metric-dropdown", "value"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        State("metric-dropdown", "value"),
    )
    def update_metric_options(run_a, run_b, current):
        a, b = get_run(run_a), get_run(run_b)
        enabled = [
            a is None or b is None or (m.available(a) and m.available(b))
            for m in AGGREGATE_METRICS
        ]
        options = _options(AGGREGATE_METRICS, enabled, "not in both runs")
        return options, _keep_or_first_enabled(current, options)

    @app.callback(
        Output("aggregate-graph", "figure"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("metric-dropdown", "value"),
    )
    def update_aggregate_graph(run_a, run_b, metric_id):
        a, b = get_run(run_a), get_run(run_b)
        metric = METRICS_BY_ID.get(metric_id)
        if a is None or b is None or metric is None:
            return default_scatter([], [], [], "", "", "")

        case_ids, values_a, values_b = [], [], []
        for case_id in shared_case_ids(a, b):
            summary_a, summary_b = a.case(case_id).summary(), b.case(case_id).summary()
            if summary_a is None or summary_b is None:
                continue
            value_a, value_b = metric.extract(summary_a), metric.extract(summary_b)
            if value_a is None or value_b is None:
                continue
            case_ids.append(case_id)
            values_a.append(value_a)
            values_b.append(value_b)

        return default_scatter(
            case_ids, values_a, values_b, a.name, b.name, metric.label
        )

    @app.callback(
        Output("tabs", "value"),
        Output("selected-case-store", "data"),
        Input("aggregate-graph", "clickData"),
        prevent_initial_call=True,
    )
    def jump_to_case(click_data):
        if not click_data or "points" not in click_data:
            return "tab-aggregate", None
        point = click_data["points"][0]
        case_id = point.get("text")
        if case_id is None:
            return "tab-aggregate", None
        return "tab-case", case_id

    @app.callback(
        Output("case-list", "options"),
        Output("case-list", "value"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("selected-case-store", "data"),
        State("case-list", "value"),
    )
    def update_case_options(run_a, run_b, selected_case, current_value):
        a, b = get_run(run_a), get_run(run_b)
        if a is None or b is None:
            return [], None
        cases = shared_case_ids(a, b)
        options = [{"label": c, "value": c} for c in cases]
        if selected_case in cases:
            return options, selected_case
        if current_value in cases:
            return options, current_value
        return options, (cases[0] if cases else None)

    @app.callback(
        Output("view-list", "options"),
        Output("view-list", "value"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        State("view-list", "value"),
    )
    def update_view_options(run_a, run_b, current):
        a, b = get_run(run_a), get_run(run_b)
        enabled = [
            a is None or b is None or (v.supported_by(a) and v.supported_by(b))
            for v in CASE_VIEWS
        ]
        options = _options(CASE_VIEWS, enabled, "not in both layouts")
        return options, _keep_or_first_enabled(current, options)

    @app.callback(
        Output("slice-slider-container", "style"),
        Output("slice-slider", "min"),
        Output("slice-slider", "max"),
        Output("slice-slider", "value"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("case-list", "value"),
        Input("view-list", "value"),
        State("slice-slider", "value"),
    )
    def update_slice_slider(run_a, run_b, case_id, view_id, current):
        hidden = ({"display": "none"}, 0, 1, 0)
        view = VIEWS_BY_ID.get(view_id)
        if not view or not view.sliceable or view.volume_path is None or not case_id:
            return hidden

        count = 0
        for run in (get_run(run_a), get_run(run_b)):
            if run is None:
                continue
            path = view.volume_path(run.case(case_id))
            if path is not None:
                count = nifti_slice_count(path)
                if count > 0:
                    break
        if count <= 0:
            return hidden
        value = (
            current if isinstance(current, int) and 0 <= current < count else count // 2
        )
        return {"display": "flex"}, 0, count - 1, value

    # Keep the selected case/view visible in its list, e.g. after a case was
    # picked by clicking a scatter point.
    app.clientside_callback(
        """
        function(_case, _view) {
            requestAnimationFrame(() => {
                document
                    .querySelectorAll('.list-panel-items .dash-options-list-option.selected')
                    .forEach((item) => item.scrollIntoView({block: 'nearest'}));
            });
            return window.dash_clientside.no_update;
        }
        """,
        Output("case-sidebar-scroll", "data"),
        Input("case-list", "value"),
        Input("view-list", "value"),
    )

    # Switching runs happens in the browser: both images are already loaded,
    # so the switch is instant and keeps the zoom/pan (see assets/viewer.js).
    app.clientside_callback(
        "function(_n, current) { return current === 'b' ? 'a' : 'b'; }",
        Output("toggle-run-store", "data"),
        Input("toggle-run-button", "n_clicks"),
        State("toggle-run-store", "data"),
        prevent_initial_call=True,
    )

    app.clientside_callback(
        """
        function(active, runA, runB) {
            const showA = active !== 'b';
            const on = {visibility: 'visible'}, off = {visibility: 'hidden'};
            const shown = showA ? runA : runB;
            return [
                showA ? on : off,
                showA ? off : on,
                showA ? 'ab-seg ab-seg-a active' : 'ab-seg ab-seg-a',
                showA ? 'ab-seg ab-seg-b' : 'ab-seg ab-seg-b active',
                shown ? (showA ? 'A · ' : 'B · ') + shown : '',
                showA ? 'viewer-badge-a' : 'viewer-badge-b',
            ];
        }
        """,
        Output("case-image-a", "style"),
        Output("case-image-b", "style"),
        Output("ab-seg-a", "className"),
        Output("ab-seg-b", "className"),
        Output("viewer-badge", "children"),
        Output("viewer-badge", "className"),
        Input("toggle-run-store", "data"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
    )

    @app.callback(
        Output("case-image-a", "src"),
        Output("case-image-b", "src"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("case-list", "value"),
        Input("view-list", "value"),
        Input("slice-slider", "value"),
    )
    def update_case_images(run_a, run_b, case_id, view_id, slice_index):
        view = VIEWS_BY_ID.get(view_id)
        if not view or not case_id:
            return None, None

        def render(run_name):
            run = get_run(run_name)
            if run is None:
                return None
            image = view.render(
                run.case(case_id), slice_index if view.sliceable else None
            )
            return image_to_data_uri(image)

        return render(run_a), render(run_b)

    return app
