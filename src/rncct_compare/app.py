"""Dash app: compare two run_rncct run folders, aggregate and per-case."""

from pathlib import Path

from dash import Dash, Input, Output, State, dcc, html

from rncct_compare.discovery import CaseContext, load_summary, shared_cases
from rncct_compare.discovery import discover_runs as _discover_runs
from rncct_compare.metrics import AGGREGATE_METRICS, METRICS_BY_ID
from rncct_compare.plotting import default_scatter
from rncct_compare.rendering import image_to_data_uri, nifti_slice_count
from rncct_compare.views import CASE_VIEWS, VIEWS_BY_ID


def create_app(base_dir: str) -> Dash:
    app = Dash(__name__, title="rNCCT run comparison")

    def run_path(run_name: str) -> str:
        return str(Path(base_dir) / run_name)

    app.layout = html.Div(
        style={"fontFamily": "sans-serif", "margin": "1.5rem"},
        children=[
            html.H2("rNCCT run comparison"),
            html.Div(
                style={"display": "flex", "gap": "1rem", "alignItems": "center"},
                children=[
                    html.Div(
                        [html.Label("Run A"), dcc.Dropdown(id="run-a-dropdown")],
                        style={"minWidth": "320px"},
                    ),
                    html.Div(
                        [html.Label("Run B"), dcc.Dropdown(id="run-b-dropdown")],
                        style={"minWidth": "320px"},
                    ),
                    html.Button("Refresh runs", id="refresh-button", n_clicks=0),
                ],
            ),
            html.Hr(),
            dcc.Store(id="selected-case-store"),
            dcc.Tabs(
                id="tabs",
                value="tab-aggregate",
                children=[
                    dcc.Tab(label="Aggregate", value="tab-aggregate"),
                    dcc.Tab(label="Case detail", value="tab-case"),
                ],
            ),
            html.Div(
                id="tab-aggregate-content",
                children=[
                    dcc.Dropdown(
                        id="metric-dropdown",
                        options=[
                            {"label": m.label, "value": m.id} for m in AGGREGATE_METRICS
                        ],
                        value=AGGREGATE_METRICS[0].id,
                        style={"maxWidth": "420px", "margin": "1rem 0"},
                    ),
                    dcc.Graph(id="aggregate-graph"),
                ],
            ),
            html.Div(
                id="tab-case-content",
                children=[
                    html.Div(
                        style={"display": "flex", "gap": "1rem", "margin": "1rem 0"},
                        children=[
                            html.Div(
                                [html.Label("Case"), dcc.Dropdown(id="case-dropdown")],
                                style={"minWidth": "220px"},
                            ),
                            html.Div(
                                [
                                    html.Label("View"),
                                    dcc.Dropdown(
                                        id="view-dropdown",
                                        options=[
                                            {"label": v.label, "value": v.id}
                                            for v in CASE_VIEWS
                                        ],
                                        value=CASE_VIEWS[0].id,
                                    ),
                                ],
                                style={"minWidth": "260px"},
                            ),
                        ],
                    ),
                    html.Div(
                        id="slice-slider-container",
                        style={"margin": "0.5rem 0 1.5rem 0", "display": "none"},
                        children=[dcc.Slider(id="slice-slider", step=1)],
                    ),
                    dcc.Store(id="toggle-run-store", data="a"),
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "center",
                            "gap": "1rem",
                            "margin": "0.5rem 0",
                        },
                        children=[
                            html.Button(id="toggle-run-button", n_clicks=0),
                            html.H4(id="active-run-label", style={"margin": 0}),
                        ],
                    ),
                    html.Img(
                        id="case-image-display",
                        style={
                            "maxWidth": "90%",
                            "maxHeight": "90%",
                            "border": "1px solid #ccc",
                        },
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
    def update_run_options(_n_clicks):
        options = [{"label": name, "value": name} for name in _discover_runs(base_dir)]
        return options, options

    @app.callback(
        Output("tab-aggregate-content", "style"),
        Output("tab-case-content", "style"),
        Input("tabs", "value"),
    )
    def toggle_tabs(tab_value):
        if tab_value == "tab-aggregate":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        Output("aggregate-graph", "figure"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("metric-dropdown", "value"),
    )
    def update_aggregate_graph(run_a, run_b, metric_id):
        if not run_a or not run_b or not metric_id:
            return default_scatter([], [], [], "", "", "")

        metric = METRICS_BY_ID[metric_id]
        path_a, path_b = run_path(run_a), run_path(run_b)
        case_ids, values_a, values_b = [], [], []
        for case_id in shared_cases(path_a, path_b):
            value_a = metric.extract(load_summary(path_a, case_id))
            value_b = metric.extract(load_summary(path_b, case_id))
            if value_a is None or value_b is None:
                continue
            case_ids.append(case_id)
            values_a.append(value_a)
            values_b.append(value_b)

        return default_scatter(case_ids, values_a, values_b, run_a, run_b, metric.label)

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
        Output("case-dropdown", "options"),
        Output("case-dropdown", "value"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("selected-case-store", "data"),
        State("case-dropdown", "value"),
    )
    def update_case_dropdown(run_a, run_b, selected_case, current_value):
        if not run_a or not run_b:
            return [], None
        cases = shared_cases(run_path(run_a), run_path(run_b))
        options = [{"label": c, "value": c} for c in cases]
        if selected_case in cases:
            return options, selected_case
        if current_value in cases:
            return options, current_value
        return options, (cases[0] if cases else None)

    @app.callback(
        Output("slice-slider-container", "style"),
        Output("slice-slider", "min"),
        Output("slice-slider", "max"),
        Output("slice-slider", "value"),
        Input("run-a-dropdown", "value"),
        Input("case-dropdown", "value"),
        Input("view-dropdown", "value"),
    )
    def update_slice_slider(run_a, case_id, view_id):
        view = VIEWS_BY_ID.get(view_id)
        if not view or not view.sliceable or not run_a or not case_id:
            return {"display": "none"}, 0, 1, 0

        count = nifti_slice_count(view.volume_path(run_path(run_a), case_id))
        if count <= 0:
            return {"display": "none"}, 0, 1, 0
        return {"display": "block"}, 0, count - 1, count // 2

    @app.callback(
        Output("toggle-run-store", "data"),
        Input("toggle-run-button", "n_clicks"),
        State("toggle-run-store", "data"),
        prevent_initial_call=True,
    )
    def flip_toggle(_n_clicks, current):
        return "b" if current == "a" else "a"

    @app.callback(
        Output("toggle-run-button", "children"),
        Output("active-run-label", "children"),
        Output("case-image-display", "src"),
        Input("run-a-dropdown", "value"),
        Input("run-b-dropdown", "value"),
        Input("case-dropdown", "value"),
        Input("view-dropdown", "value"),
        Input("slice-slider", "value"),
        Input("toggle-run-store", "data"),
    )
    def update_case_image(run_a, run_b, case_id, view_id, slice_index, active):
        view = VIEWS_BY_ID.get(view_id)
        active_run, other_run = (run_a, run_b) if active == "a" else (run_b, run_a)

        if not view or not run_a or not run_b or not case_id:
            return "Toggle run", active_run or "", None

        ctx = CaseContext(
            run_path(active_run), case_id, slice_index if view.sliceable else None
        )
        image = image_to_data_uri(view.render(ctx))
        button_label = f"Showing {active_run} (click for {other_run})"
        return button_label, active_run, image

    return app
