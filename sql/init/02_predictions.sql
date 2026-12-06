CREATE SCHEMA IF NOT EXISTS feature_store;

-- Прогнозы модели, посчитанные consumer по потоку telemetry.raw (по одному на цикл двигателя)
CREATE TABLE IF NOT EXISTS feature_store.predictions (
    dataset     text             NOT NULL,
    unit_id     integer          NOT NULL,
    cycle       integer          NOT NULL,
    probability double precision NOT NULL,
    threshold   double precision NOT NULL,
    alert       boolean          NOT NULL,
    scored_at   timestamptz      NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset, unit_id, cycle)
);
