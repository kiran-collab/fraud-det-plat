"""SparkSession factory with a local Hive metastore."""

from __future__ import annotations

import os

from pyspark.sql import SparkSession

import conf


def build(app: str, shuffle_partitions: int = 16) -> SparkSession:
    os.environ.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@17")
    # In local mode the JVM is launched by the py4j gateway BEFORE the builder's
    # config is read, so spark.driver.memory set below would be ignored. It has
    # to arrive as a submit arg.
    # 4g is enough for the 40k fixture but not for the real 590,540 rows, where
    # j04's windowing stage shuffles the whole table. Overridable so a smaller
    # machine or CI runner can dial it back without editing code.
    mem = os.environ.get("IEEE_SPARK_MEM", "10g")
    os.environ.setdefault(
        "PYSPARK_SUBMIT_ARGS", f"--driver-memory {mem} --executor-memory {mem} pyspark-shell"
    )
    conf.WAREHOUSE.mkdir(parents=True, exist_ok=True)
    s = (
        SparkSession.builder.appName(app)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        # Hive support gives real partitioned, metastore-registered tables rather
        # than a directory of parquet that merely looks partitioned.
        .enableHiveSupport()
        .config("spark.sql.warehouse.dir", str(conf.WAREHOUSE))
        # MUST carry the spark.hadoop. prefix. Without it Spark logs
        # "Ignoring non-Spark config property" and silently falls back to a
        # metastore_db in the CURRENT WORKING DIRECTORY -- so the same job sees
        # a different catalog depending on where it was launched from, and a
        # table written by one run is invisible to the next.
        .config(
            "spark.hadoop.javax.jdo.option.ConnectionURL",
            f"jdbc:derby:;databaseName={conf.LAKE_ROOT}/metastore_db;create=true",
        )
        .config("spark.driver.extraJavaOptions", f"-Dderby.system.home={conf.LAKE_ROOT}")
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.ui.enabled", "false")
        # Required to overwrite one partition without wiping its siblings.
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("ERROR")
    return s
