-- Assumes keyspace fraud with NetworkTopologyStrategy
CREATE KEYSPACE IF NOT EXISTS fraud WITH replication = {'class': 'SimpleStrategy', 'replication_factor': 1};

USE fraud;

CREATE TABLE IF NOT EXISTS entity_state (
    entity_type text,
    entity_id text,
    embedding blob,
    bdi double,
    updated_at timestamp,
    PRIMARY KEY ((entity_type), entity_id)
);

CREATE TABLE IF NOT EXISTS transactions (
    card text,
    event_ts timestamp,
    amount double,
    device text,
    merchant text,
    product_cd text,
    is_fraud tinyint,
    PRIMARY KEY ((card), event_ts)
) WITH CLUSTERING ORDER BY (event_ts DESC);

CREATE TABLE IF NOT EXISTS predictions (
    card text,
    event_ts timestamp,
    score double,
    bdi double,
    pred double,
    device text,
    merchant text,
    amount double,
    is_fraud tinyint,
    PRIMARY KEY ((card), event_ts)
) WITH CLUSTERING ORDER BY (event_ts DESC);

