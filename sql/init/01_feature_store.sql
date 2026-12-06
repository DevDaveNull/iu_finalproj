CREATE SCHEMA IF NOT EXISTS feature_store;

CREATE TABLE IF NOT EXISTS feature_store.engine_cycle_features (
    dataset           text        NOT NULL,
    unit_id         integer     NOT NULL,
    cycle             integer     NOT NULL,
    sensor_7_mean_5   double precision,
    sensor_14_mean_5  double precision,
    sensor_9_mean_10  double precision,
    sensor_15_mean_5  double precision,
    sensor_11_mean_5  double precision,
    sensor_17_mean_10 double precision,
    loaded_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (dataset, unit_id, cycle)
);

CREATE OR REPLACE FUNCTION feature_store.fill_history(p_dataset text, p_source regclass)
RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    n integer;
BEGIN
    EXECUTE format($q$
        INSERT INTO feature_store.engine_cycle_features (
            dataset, unit_id, cycle,
            sensor_7_mean_5, sensor_14_mean_5, sensor_9_mean_10,
            sensor_15_mean_5, sensor_11_mean_5, sensor_17_mean_10)
        SELECT
            %L, unit_id, cycle,
            AVG(sensor_7)  OVER w5,
            AVG(sensor_14) OVER w5,
            AVG(sensor_9)  OVER w10,
            AVG(sensor_15) OVER w5,
            AVG(sensor_11) OVER w5,
            AVG(sensor_17) OVER w10
        FROM %s
        WINDOW
            w5  AS (PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 4 PRECEDING AND CURRENT ROW),
            w10 AS (PARTITION BY unit_id ORDER BY cycle ROWS BETWEEN 9 PRECEDING AND CURRENT ROW)
        ON CONFLICT (dataset, unit_id, cycle) DO UPDATE SET
            sensor_7_mean_5   = EXCLUDED.sensor_7_mean_5,
            sensor_14_mean_5  = EXCLUDED.sensor_14_mean_5,
            sensor_9_mean_10  = EXCLUDED.sensor_9_mean_10,
            sensor_15_mean_5  = EXCLUDED.sensor_15_mean_5,
            sensor_11_mean_5  = EXCLUDED.sensor_11_mean_5,
            sensor_17_mean_10 = EXCLUDED.sensor_17_mean_10,
            loaded_at         = now()
    $q$, p_dataset, p_source);
    GET DIAGNOSTICS n = ROW_COUNT;
    RETURN n;
END;
$$;

CREATE TABLE IF NOT EXISTS feature_store.engine_type_attributes (
    model        text PRIMARY KEY,
    thrust_lbf   integer NOT NULL,
    bypass_ratio double precision NOT NULL,
    spool_count  integer NOT NULL,
    document_id  text NOT NULL,
    source_url   text NOT NULL,
    pdf_sha256   text NOT NULL,
    fetched_at   timestamptz NOT NULL
);