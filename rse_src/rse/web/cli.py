from __future__ import annotations

import argparse
from getpass import getpass

from rse.config import AppConfig
from rse.logging_setup import configure_logging

from .application import WebApplication


def main(argv=None):
    parser = argparse.ArgumentParser(description="RSE local web application")
    parser.add_argument("command", nargs="?", choices=["serve", "init-admin"], default="serve")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    config = AppConfig.load(args.config)
    config.paths.ensure_runtime()
    configure_logging(config.paths.log)
    app = WebApplication(config)
    if args.command == "init-admin":
        store = app.auth
        if store.database.exists() and store.user_count() > 0:
            raise SystemExit("An admin account already exists")
        username = input("Level 1 admin username: ").strip()
        password = getpass("Level 1 admin password (12+ characters): ")
        store.validate_user(username, password)
        if not store.key_file.exists():
            store.create_key()
        store.add_user(username, password, 1)
        app.sources.encrypt_legacy_admin_locations()
        print(f"Level 1 admin created. Back up the existing key: {store.key_file}")
        return
    if config.paths.admin_key.is_file():
        app.sources.encrypt_legacy_admin_locations()
    server = app.make_server()
    print(f"RSE website: http://{config.web.host}:{config.web.port}/", flush=True)
    server.run()
