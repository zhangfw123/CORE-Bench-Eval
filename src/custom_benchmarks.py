from __future__ import annotations

import mteb
from mteb.benchmarks import BENCHMARK_REGISTRY
from mteb.benchmarks.benchmark import Benchmark
from mteb.overview import get_tasks

from .tasks.code_CPRet import *
from .tasks.code_CLARC import *
from .tasks.core_bench_level2_tasks import *
from .tasks.core_bench_level3_tasks import *
from .tasks.core_bench_rewrite_tasks import *

TASKS_REGISTRY = mteb.overview.create_name_to_task_mapping()
mteb.TASKS_REGISTRY.update(TASKS_REGISTRY)


def update_benchmarks(benchmarks: list[Benchmark]) -> None:
    for benchmark in benchmarks:
        BENCHMARK_REGISTRY[benchmark.name] = benchmark


CORE_BENCH_LEVEL1_TASKS = [
    "AppsRetrieval",
    "CLARC",
    "COIRCodeSearchNetRetrieval",
    "CPRet",
    "CodeFeedbackST",
    "CodeSearchNetCCRetrieval",
    "CodeSearchNetRetrieval",
    "CodeTransOceanContest",
    "CodeTransOceanDL",
    "CosQA",
    "SyntheticText2SQL",
]

CORE_BENCH_LEVEL1 = Benchmark(
    name="CORE_BENCH_LEVEL1",
    tasks=get_tasks(tasks=CORE_BENCH_LEVEL1_TASKS),
    description="CORE-Bench Level-1 code-understanding retrieval tasks",
    citation="",
    contacts=["CORE Bench"],
)


CORE_BENCH_LEVEL2_TASKS = [
    "CORE_L2_SWEBenchProRetrieval",
    "CORE_L2_SWEBenchVerifiedRetrieval",
    "CORE_L2_SWEBenchLiveRetrieval",
    "CORE_L2_SWEBenchPlusPlusRetrieval",
    "CORE_L2_SWEBenchPlusRetrieval",
    "CORE_L2_MultiSWEBenchRetrieval",
    "CORE_L2_SWEBenchMultilingualRetrieval",
]

CORE_BENCH_LEVEL2 = Benchmark(
    name="CORE_BENCH_LEVEL2",
    tasks=get_tasks(tasks=CORE_BENCH_LEVEL2_TASKS),
    description="CORE-Bench Level-2: filter-mode agentic code retrieval",
    citation="",
    contacts=["CORE Bench"],
)


CORE_BENCH_LEVEL3_TASKS = [
    "CORE_L3_SWEBenchProRetrieval",
    "CORE_L3_SWEBenchVerifiedRetrieval",
    "CORE_L3_MultiSWEBenchRetrieval",
    "CORE_L3_SWEBenchMultilingualRetrieval",
]

CORE_BENCH_LEVEL3 = Benchmark(
    name="CORE_BENCH_LEVEL3",
    tasks=get_tasks(tasks=CORE_BENCH_LEVEL3_TASKS),
    description="CORE-Bench Level-3: filter-mode agentic code retrieval",
    citation="",
    contacts=["CORE Bench"],
)


CORE_BENCH_LEVEL2_REWRITE_TASKS = [
    "CORE_REWRITE_L2_SWEBenchProRetrieval",
    "CORE_REWRITE_L2_SWEBenchVerifiedRetrieval",
    "CORE_REWRITE_L2_SWEBenchLiveRetrieval",
    "CORE_REWRITE_L2_SWEBenchPlusPlusRetrieval",
    "CORE_REWRITE_L2_SWEBenchPlusRetrieval",
    "CORE_REWRITE_L2_MultiSWEBenchRetrieval",
    "CORE_REWRITE_L2_SWEBenchMultilingualRetrieval",
]

CORE_BENCH_LEVEL2_REWRITE = Benchmark(
    name="CORE_BENCH_LEVEL2_REWRITE",
    tasks=get_tasks(tasks=CORE_BENCH_LEVEL2_REWRITE_TASKS),
    description="CORE-Bench Level-2 with rewritten queries",
    citation="",
    contacts=["CORE Bench"],
)


CORE_BENCH_LEVEL3_REWRITE_TASKS = [
    "CORE_REWRITE_L3_SWEBenchProRetrieval",
    "CORE_REWRITE_L3_SWEBenchVerifiedRetrieval",
    "CORE_REWRITE_L3_MultiSWEBenchRetrieval",
    "CORE_REWRITE_L3_SWEBenchMultilingualRetrieval",
]

CORE_BENCH_LEVEL3_REWRITE = Benchmark(
    name="CORE_BENCH_LEVEL3_REWRITE",
    tasks=get_tasks(tasks=CORE_BENCH_LEVEL3_REWRITE_TASKS),
    description="CORE-Bench Level-3 with rewritten queries",
    citation="",
    contacts=["CORE Bench"],
)


update_benchmarks(
    [
        CORE_BENCH_LEVEL1,
        CORE_BENCH_LEVEL2,
        CORE_BENCH_LEVEL3,
        CORE_BENCH_LEVEL2_REWRITE,
        CORE_BENCH_LEVEL3_REWRITE,
    ]
)
