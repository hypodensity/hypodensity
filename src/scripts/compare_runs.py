from dataclasses import dataclass

import datargs
from datargs import parse

from rncct_compare.app import create_app


@dataclass
class Config:
    base_dir: str = datargs.arg(
        default="/mnt/NAS/DATABASES/RUNS",
        help="Parent folder containing run folders",
        metavar="path",
    )
    host: str = datargs.arg(default="127.0.0.1", help="Host to bind the server to")
    port: int = datargs.arg(default=8050, help="Port to bind the server to")
    debug: bool = datargs.arg(
        default=False, help="Run the Dash dev server in debug mode"
    )


def main() -> None:
    config = parse(Config)
    app = create_app(config.base_dir)
    app.run(host=config.host, port=config.port, debug=config.debug)


if __name__ == "__main__":
    main()
