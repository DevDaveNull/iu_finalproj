-- Слой Enriched хранит признаки из слоя features + атрибуты 
-- типа двигателя (NASA, скрейпинг PDF файла).

CREATE SCHEMA IF NOT EXISTS enriched;

DROP TABLE IF EXISTS enriched.train_fd001;
CREATE TABLE enriched.train_fd001 AS
SELECT f.*,
       a.thrust_lbf,
       a.bypass_ratio,
       a.spool_count,
       a.document_id AS attributes_source
FROM features.train_fd001 f
CROSS JOIN feature_store.engine_type_attributes a
WHERE a.model = 'CMAPSS';

DROP TABLE IF EXISTS enriched.test_fd001;
CREATE TABLE enriched.test_fd001 AS
SELECT f.*,
       a.thrust_lbf,
       a.bypass_ratio,
       a.spool_count,
       a.document_id AS attributes_source
FROM features.test_fd001 f
CROSS JOIN feature_store.engine_type_attributes a
WHERE a.model = 'CMAPSS';

CREATE INDEX IF NOT EXISTS ix_enriched_train_unit_cycle ON enriched.train_fd001 (unit_id, cycle);
CREATE INDEX IF NOT EXISTS ix_enriched_test_unit_cycle  ON enriched.test_fd001  (unit_id, cycle);