from funding_sim_lab.settings import load_settings
from funding_sim_lab.storage.schema import init_db


def main() -> None:
    settings = load_settings()
    init_db(settings.app.db_url)
    print(f"initialized database: {settings.app.db_url}")


if __name__ == "__main__":
    main()
