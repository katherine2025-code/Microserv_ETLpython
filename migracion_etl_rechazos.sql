-- ==========================================================================
-- CAPA DE RECHAZOS DEL ETL (marco DAMA — dimensión de Consistencia/Validez)
-- --------------------------------------------------------------------------
-- Los registros que NO cumplen una regla de calidad (ej. habitaciones ocupadas
-- mayores que las disponibles, o sin capacidad conocida) se guardan AQUÍ con su
-- motivo, en lugar de cargarse en ocupacion_hotelera o truncarse en silencio.
-- Es la evidencia documentada de que el proceso ETL rechaza (no imputa, no
-- trunca) lo que viene fuera de regla. Ver ots_app_encuestas.py.
--
-- Ejecutar UNA sola vez en la base de datos (o agregarla al esquema automático
-- del backend). El ETL ya es NULL-safe: si la tabla no existe, informa en las
-- advertencias y no persiste (los rechazos solo se reportan).
-- ==========================================================================

CREATE TABLE IF NOT EXISTS etl_rechazos (
  id_rechazo               INT AUTO_INCREMENT PRIMARY KEY,
  tipo_encuesta            VARCHAR(20)  NOT NULL COMMENT 'hotel | turista',
  motivo                   VARCHAR(120) NOT NULL COMMENT 'Regla incumplida (ej. ocupadas>disponibles)',
  hotel                    VARCHAR(255) NULL     COMMENT 'Nombre del establecimiento rechazado',
  fecha                    DATE         NULL     COMMENT 'Día de ocupación del registro rechazado',
  habitaciones_ocupadas    INT          NULL,
  habitaciones_disponibles INT          NULL,
  detalle                  JSON         NULL     COMMENT 'Valores crudos del registro rechazado',
  id_respuesta             INT          NULL     COMMENT 'id de origen en respuestas_encuestas (trazabilidad)',
  created_at               DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP
);
