-- Runs once, the first time the PostgreSQL volume is created.
-- The `atlasml` database (the prediction log) is created by POSTGRES_DB;
-- MLflow keeps its runs and model registry in a database of its own.
CREATE DATABASE mlflow;
