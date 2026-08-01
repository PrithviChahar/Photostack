from sqlalchemy import inspect

from app import models  # noqa: F401 - registers models on Base.metadata
from app.db import Base, engine


def main():
    Base.metadata.create_all(engine)
    tables = inspect(engine).get_table_names()
    print(f"Created/verified tables: {', '.join(tables)}")


if __name__ == "__main__":
    main()
