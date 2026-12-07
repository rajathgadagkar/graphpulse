#!/usr/bin/env bash
# Apache Hadoop Streaming Launcher for 2-Stage MapReduce Triangle Counting
# Usage: bash scripts/run_hadoop_graphs.sh <hdfs_edges_input> <hdfs_output_dir> [num_reducers]

set -euo pipefail

INPUT_HDFS="${1:?Usage: $0 <hdfs_edges_input> <hdfs_output_dir> [num_reducers]}"
OUTPUT_HDFS="${2:?Missing HDFS output path}"
NUM_REDUCERS="${3:-4}"

HADOOP_STREAMING_JAR="${HADOOP_STREAMING_JAR:-$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming-3.3.6.jar}"
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STAGE1_OUT="${OUTPUT_HDFS}_stage1"

hdfs dfs -rm -r -f "$STAGE1_OUT" "$OUTPUT_HDFS" || true

# Stage 1: Canonical Edge Orientation & Wedge Enumeration
hadoop jar "$HADOOP_STREAMING_JAR" \
    -D mapreduce.job.name="GraphPulse-TriangleCount-Stage1" \
    -D mapreduce.job.reduces="$NUM_REDUCERS" \
    -files "$SCRIPT_DIR/src/mapreduce/tc_job1_mapper.py,$SCRIPT_DIR/src/mapreduce/tc_job1_reducer.py" \
    -mapper "python3 tc_job1_mapper.py" \
    -reducer "python3 tc_job1_reducer.py" \
    -input "$INPUT_HDFS" \
    -output "$STAGE1_OUT"

# Stage 2: Triangle Closure & Count
hadoop jar "$HADOOP_STREAMING_JAR" \
    -D mapreduce.job.name="GraphPulse-TriangleCount-Stage2" \
    -D mapreduce.job.reduces="$NUM_REDUCERS" \
    -files "$SCRIPT_DIR/src/mapreduce/tc_job2_reducer.py" \
    -mapper "cat" \
    -reducer "python3 tc_job2_reducer.py" \
    -input "$STAGE1_OUT" \
    -output "$OUTPUT_HDFS"

echo "2-Stage Hadoop Streaming Triangle Counting complete. Partial counts in $OUTPUT_HDFS"
