# PyFlink streaming job for incremental GNN scoring
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, Iterable

import aiohttp
from cassandra.cluster import Cluster
from pyflink.common import Configuration, Row, Types
from pyflink.common.serialization import SimpleStringSchema
from pyflink.common.watermark_strategy import WatermarkStrategy
from pyflink.datastream import (
    DataStream,
    KeySelector,
    MapFunction,
    RuntimeContext,
    StreamExecutionEnvironment,
)
from pyflink.datastream.connectors.kafka import KafkaOffsetsInitializer, KafkaSource
from pyflink.datastream.functions import ProcessFunction, RichSinkFunction
from pyflink.datastream.state import MapStateDescriptor

KAFKA_BROKERS = os.getenv("KAFKA_BROKERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "fraud_tx")
CASSANDRA_HOST = os.getenv("CASSANDRA_HOST", "cassandra")
STATE_DIR = os.getenv("FLINK_STATE_DIR", "file:///flink/checkpoints")


class ParseEvent(MapFunction):
    def map(self, value: str) -> Dict[str, Any]:
        return json.loads(value)


class EventKey(KeySelector):
    def get_key(self, value: Dict[str, Any]) -> str:
        return value["card"]


class IncrementalGNNOperator(ProcessFunction):
    def open(self, runtime_context: RuntimeContext) -> None:
        descriptor = MapStateDescriptor(
            "entity_state", Types.STRING(), Types.PICKLED_BYTE_ARRAY()
        )
        self.state = runtime_context.get_map_state(descriptor)

    def process_element(
        self, value: Dict[str, Any], ctx: "ProcessFunction.Context"
    ) -> Iterable[Row]:
        card = value["card"]
        prev_state = self.state.get(card)
        score = 0.5
        bdi = 0.0
        if prev_state:
            score = min(0.99, prev_state["score"] * 0.8 + value["bdi_seed"] * 0.2)
            bdi = abs(score - prev_state["score"])
        next_state = {"score": score, "bdi": bdi, "ts": value["transaction_dt"]}
        self.state.put(card, next_state)
        yield Row(
            card=card,
            score=score,
            bdi=bdi,
            amount=value["amount"],
            device=value["device"],
            merchant=value["merchant"],
            event_ts=value["event_ts"],
            is_fraud=value["is_fraud"],
        )


class AsyncInference(MapFunction):
    def open(self, runtime_context: RuntimeContext) -> None:
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.session = self.loop.run_until_complete(aiohttp.ClientSession().__aenter__())  # type: ignore[attr-defined]

    def close(self) -> None:
        self.loop.run_until_complete(self.session.__aexit__(None, None, None))
        self.loop.close()

    def map(self, value: Row) -> Row:
        payload = {
            "card_features": [[value.amount, value.score]],
            "device_features": [[value.bdi, value.amount]],
            "merchant_features": [[value.amount, value.score]],
            "edge_index": [[0, 1], [1, 2]],
        }
        resp = self.loop.run_until_complete(
            self.session.post("http://serving:8000/infer", json=payload)
        )
        data = self.loop.run_until_complete(resp.json())
        return Row(
            card=value.card,
            score=value.score,
            bdi=value.bdi,
            pred=data["scores"][0],
            amount=value.amount,
            device=value.device,
            merchant=value.merchant,
            event_ts=value.event_ts,
            is_fraud=value.is_fraud,
        )


class CassandraSink(RichSinkFunction):
    def open(self, runtime_context: RuntimeContext) -> None:
        cluster = Cluster([CASSANDRA_HOST])
        self.session = cluster.connect()

    def close(self) -> None:
        self.session.shutdown()

    def invoke(self, value: Row) -> None:
        self.session.execute(
            """
            INSERT INTO fraud.predictions(card, event_ts, score, bdi, pred, device, merchant, amount, is_fraud)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                value.card,
                value.event_ts,
                value.score,
                value.bdi,
                value.pred,
                value.device,
                value.merchant,
                value.amount,
                value.is_fraud,
            ),
        )


def build_env() -> StreamExecutionEnvironment:
    config = Configuration()
    config.set_string("state.backend", "rocksdb")
    config.set_boolean("execution.checkpointing.unaligned", True)
    env = StreamExecutionEnvironment.get_execution_environment(config)
    env.enable_checkpointing(5000)
    env.get_checkpoint_config().set_checkpoint_storage(STATE_DIR)
    return env


def build_stream(env: StreamExecutionEnvironment) -> DataStream:
    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(KAFKA_BROKERS)
        .set_topics(KAFKA_TOPIC)
        .set_group_id("fraud-flink")
        .set_value_only_deserializer(SimpleStringSchema())
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .build()
    )
    ds = env.from_source(source, WatermarkStrategy.for_monotonous_timestamps(), "kafka")
    events = ds.map(ParseEvent())
    scored = events.key_by(EventKey()).process(IncrementalGNNOperator())
    enriched = scored.map(AsyncInference())
    enriched.add_sink(CassandraSink())
    return enriched


def main() -> None:
    env = build_env()
    build_stream(env)
    env.execute("fraud-flink-job")


if __name__ == "__main__":
    main()
