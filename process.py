"""
Core Processing Module for Cloud-Based Parallel Data Processing Service.
Contains all Spark data processing logic, ML tasks, and performance evaluation.
No UI code - pure processing functions.
"""

import os
import json
import time
import uuid
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, StringType
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.clustering import KMeans
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.regression import LinearRegression, IsotonicRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    RegressionEvaluator,
    ClusteringEvaluator
)
from pyspark.ml.fpm import FPGrowth


# ============================================================
# Spark Session Management
# ============================================================
def create_spark_session(app_name: str = "CloudDataProcessing", 
                         master: str = "local[*]") -> SparkSession:
    """Create and configure Spark session."""
    spark = (SparkSession.builder
             .master(master)
             .appName(app_name)
             .config("spark.ui.enabled", "false")
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ============================================================
# Data Loading & Inspection
# ============================================================
def load_dataset(spark: SparkSession, file_path: str) -> DataFrame:
    """Load CSV, JSON, or Parquet file into Spark DataFrame."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".csv":
        df = (spark.read
              .option("header", "true")
              .option("inferSchema", "true")
              .csv(str(path.resolve())))
    elif ext == ".json":
        df = (spark.read
              .option("multiLine", "true")
              .json(str(path.resolve())))
    elif ext == ".parquet":
        df = spark.read.parquet(str(path.resolve()))
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    renamed = []
    seen = set()
    for c in df.columns:
        safe = c.strip().replace(".", "_").replace(" ", "_").replace("-", "_")
        base = safe
        i = 1
        while safe in seen:
            safe = f"{base}_{i}"
            i += 1
        seen.add(safe)
        renamed.append((c, safe))
    for old_name, new_name in renamed:
        if old_name != new_name:
            df = df.withColumnRenamed(old_name, new_name)
    return df


def get_dataset_info(df: DataFrame) -> Dict[str, Any]:
    """Extract basic dataset information."""
    total_rows = df.count()
    total_cols = len(df.columns)
    
    schema_info = [
        {"column": field.name, "data_type": str(field.dataType)}
        for field in df.schema.fields
    ]
    
    # Sample preview (first 100 rows as pandas)
    preview_pdf = df.limit(100).toPandas()
    
    return {
        "rows": total_rows,
        "columns": total_cols,
        "column_names": df.columns,
        "schema": schema_info,
        "preview": preview_pdf.to_dict(orient="records")
    }


# ============================================================
# Data Quality Metrics (5+ metrics)
# ============================================================
def calculate_quality_metrics(df: DataFrame) -> Dict[str, Any]:
    """Calculate at least 5 data quality metrics using Spark."""
    original_rows = df.count()
    total_cols = len(df.columns)
    
    # 1. Duplicate rows
    duplicate_rows = original_rows - df.dropDuplicates().count()
    
    # 2. Missing values (NULL + NaN for numeric)
    missing_exprs = []
    for i, field in enumerate(df.schema.fields):
        col_expr = F.col(field.name)
        if isinstance(field.dataType, NumericType):
            missing_cond = col_expr.isNull() | F.isnan(col_expr)
        else:
            missing_cond = col_expr.isNull()
        missing_exprs.append(
            F.sum(F.when(missing_cond, 1).otherwise(0)).alias(f"missing_{i}")
        )
    
    missing_summary = df.agg(*missing_exprs).first()
    total_missing = sum(missing_summary[f"missing_{i}"] or 0 for i in range(total_cols))
    
    # 3. Distinct value counts per column
    distinct_counts = {}
    for col_name in df.columns:
        distinct_counts[col_name] = df.select(col_name).distinct().count()
    
    # 4. Min/Max for numeric columns
    numeric_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]
    min_max = {}
    if numeric_cols:
        stats = df.select(*[F.min(F.col(c)).alias(f"{c}_min") for c in numeric_cols] +
                          [F.max(F.col(c)).alias(f"{c}_max") for c in numeric_cols]).first()
        for c in numeric_cols:
            min_max[c] = {"min": stats[f"{c}_min"], "max": stats[f"{c}_max"]}
    
    # 5. Mean/Median for numeric columns (approx)
    mean_vals = {}
    if numeric_cols:
        means = df.select(*[F.mean(F.col(c)).alias(f"{c}_mean") for c in numeric_cols]).first()
        for c in numeric_cols:
            mean_vals[c] = means[f"{c}_mean"]
    
    # 6. Completeness percentage
    total_cells = original_rows * total_cols
    completeness = ((total_cells - total_missing) / total_cells * 100) if total_cells > 0 else 0.0
    
    # 7. Dataset size estimate (MB) from a sample, without a Python RDD worker
    sample_rows = min(original_rows, 1000)
    if sample_rows > 0:
        sample_pdf = df.limit(sample_rows).toPandas()
        sample_bytes = sample_pdf.memory_usage(deep=True).sum()
        size_mb = (sample_bytes / len(sample_pdf)) * original_rows / (1024 * 1024)
    else:
        size_mb = 0.0
    
    return {
        "total_rows": original_rows,
        "total_columns": total_cols,
        "duplicate_rows": duplicate_rows,
        "missing_values": total_missing,
        "distinct_counts": distinct_counts,
        "min_max": min_max,
        "mean_values": mean_vals,
        "completeness_pct": round(completeness, 2),
        "estimated_size_mb": round(size_mb, 2)
    }


# ============================================================
# Data Cleaning Operations (2+ operations)
# ============================================================
def clean_data(df: DataFrame, 
               remove_duplicates: bool = True,
               remove_missing: bool = True,
               fill_numeric_missing: bool = False) -> Tuple[DataFrame, Dict[str, Any]]:
    """Apply cleaning operations and return cleaned DF + stats."""
    original_rows = df.count()
    cleaned_df = df
    
    if remove_duplicates:
        cleaned_df = cleaned_df.dropDuplicates()
    
    if remove_missing:
        cleaned_df = cleaned_df.dropna()
    elif fill_numeric_missing:
        # Fill numeric missing with column mean
        numeric_cols = [f.name for f in cleaned_df.schema.fields if isinstance(f.dataType, NumericType)]
        for col_name in numeric_cols:
            mean_val = cleaned_df.select(F.mean(F.col(col_name))).first()[0]
            if mean_val is not None:
                cleaned_df = cleaned_df.fillna({col_name: mean_val})
    
    cleaned_rows = cleaned_df.count()
    removed = original_rows - cleaned_rows
    
    stats = {
        "before_rows": original_rows,
        "after_rows": cleaned_rows,
        "removed_rows": removed,
        "operations_applied": {
            "remove_duplicates": remove_duplicates,
            "remove_missing": remove_missing,
            "fill_numeric_missing": fill_numeric_missing
        }
    }
    
    return cleaned_df, stats


# ============================================================
# Spark SQL Analytics
# ============================================================
def run_spark_sql_analytics(df: DataFrame, spark: SparkSession) -> List[Dict[str, Any]]:
    """Run descriptive SQL analytics. Returns list of result dicts with dataframes."""
    df.createOrReplaceTempView("dataset")
    results = []
    
    # Try common column patterns - adapt based on actual columns
    cols = df.columns
    
    # Analysis 1: Categorical distribution (first string column)
    str_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, StringType)]
    if str_cols:
        cat_col = str_cols[0]
        try:
            cat_dist = spark.sql(f"""
                SELECT `{cat_col}`, COUNT(*) as count
                FROM dataset
                GROUP BY `{cat_col}`
                ORDER BY count DESC
                LIMIT 20
            """)
            results.append({
                "title": f"Distribution by {cat_col}",
                "data": cat_dist.toPandas().to_dict(orient="records"),
                "chart_type": "bar",
                "x": cat_col,
                "y": "count"
            })
        except:
            pass
    
    # Analysis 2: Numeric stats by category (if both exist)
    if str_cols and len([c for c in cols if c in [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]]) > 0:
        num_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]
        if num_cols:
            try:
                num_by_cat = spark.sql(f"""
                    SELECT `{str_cols[0]}`, AVG(`{num_cols[0]}`) as avg_{num_cols[0]}
                    FROM dataset
                    GROUP BY `{str_cols[0]}`
                    ORDER BY avg_{num_cols[0]} DESC
                """)
                results.append({
                    "title": f"Average {num_cols[0]} by {str_cols[0]}",
                    "data": num_by_cat.toPandas().to_dict(orient="records"),
                    "chart_type": "bar",
                    "x": str_cols[0],
                    "y": f"avg_{num_cols[0]}"
                })
            except:
                pass
    
    # Analysis 3: Target distribution (common target names)
    target_candidates = ["purchased", "target", "label", "class", "outcome", "y"]
    target_col = next((c for c in target_candidates if c in cols), None)
    if target_col:
        try:
            target_dist = spark.sql(f"""
                SELECT `{target_col}`, COUNT(*) as count
                FROM dataset
                GROUP BY `{target_col}`
                ORDER BY count DESC
            """)
            results.append({
                "title": f"Target Distribution ({target_col})",
                "data": target_dist.toPandas().to_dict(orient="records"),
                "chart_type": "pie",
                "x": target_col,
                "y": "count"
            })
        except:
            pass
    
    return results


# ============================================================
# Machine Learning Tasks (4 tasks: 1 supervised + 1 unsupervised + 2 extra)
# ============================================================
def run_kmeans_clustering(df: DataFrame, 
                          feature_cols: List[str] = None,
                          k: int = 3,
                          seed: int = 42) -> Dict[str, Any]:
    """Unsupervised: K-Means clustering."""
    if feature_cols is None:
        feature_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, NumericType)]
    
    if len(feature_cols) < 2:
        return {"error": "Need at least 2 numeric columns for K-Means"}
    
    # Prepare data
    cluster_df = df.select(*feature_cols).dropna()
    
    if cluster_df.count() == 0:
        return {"error": "No data after dropping NA"}
    
    # Pipeline: assemble -> scale -> kmeans
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="scaled_features", 
                            withStd=True, withMean=True)
    kmeans = KMeans(k=k, seed=seed, featuresCol="scaled_features", predictionCol="cluster")
    
    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipeline.fit(cluster_df)
    predictions = model.transform(cluster_df)
    
    # Evaluate
    evaluator = ClusteringEvaluator(featuresCol="scaled_features", 
                                    predictionCol="cluster", metricName="silhouette")
    silhouette = evaluator.evaluate(predictions)
    
    # Cluster counts
    cluster_counts = (predictions.groupBy("cluster").count()
                      .orderBy("cluster").toPandas().to_dict(orient="records"))
    
    # Sample predictions
    sample_preds = predictions.select("cluster", *feature_cols).limit(100).toPandas().to_dict(orient="records")
    
    return {
        "algorithm": "K-Means Clustering",
        "type": "unsupervised",
        "silhouette_score": round(silhouette, 4),
        "k": k,
        "features_used": feature_cols,
        "cluster_distribution": cluster_counts,
        "sample_predictions": sample_preds
    }


def run_linear_regression(df: DataFrame,
                          target_col: str,
                          feature_cols: List[str] = None,
                          test_frac: float = 0.3,
                          seed: int = 42) -> Dict[str, Any]:
    """Supervised: Linear Regression."""
    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found"}
    
    if feature_cols is None:
        feature_cols = [f.name for f in df.schema.fields 
                        if isinstance(f.dataType, NumericType) and f.name != target_col]
    
    if not feature_cols:
        return {"error": "No numeric feature columns available"}
    
    # Prepare data
    ml_df = df.select(*feature_cols, target_col).dropna()
    if ml_df.count() == 0:
        return {"error": "No data after dropping NA"}
    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    lr = LinearRegression(featuresCol="features", labelCol=target_col, maxIter=20)
    pipeline = Pipeline(stages=[assembler, lr])
    
    train, test = ml_df.randomSplit([1-test_frac, test_frac], seed=seed)
    model = pipeline.fit(train)
    predictions = model.transform(test)
    
    # Evaluate
    evaluator_rmse = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="rmse")
    evaluator_r2 = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")
    evaluator_mae = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="mae")
    
    rmse = evaluator_rmse.evaluate(predictions)
    r2 = evaluator_r2.evaluate(predictions)
    mae = evaluator_mae.evaluate(predictions)
    
    # Coefficients
    lr_model = model.stages[-1]
    coefs = dict(zip(feature_cols, lr_model.coefficients.toArray().tolist()))
    
    sample_preds = predictions.select(target_col, "prediction").limit(100).toPandas().to_dict(orient="records")
    
    return {
        "algorithm": "Linear Regression",
        "type": "supervised",
        "target": target_col,
        "features": feature_cols,
        "metrics": {"rmse": round(rmse, 4), "r2": round(r2, 4), "mae": round(mae, 4)},
        "coefficients": coefs,
        "intercept": round(lr_model.intercept, 4),
        "sample_predictions": sample_preds
    }


def run_logistic_regression(df: DataFrame,
                            target_col: str,
                            feature_cols: List[str] = None,
                            test_frac: float = 0.3,
                            seed: int = 42) -> Dict[str, Any]:
    """Supervised: Logistic Regression (classification)."""
    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found"}
    
    if feature_cols is None:
        feature_cols = [f.name for f in df.schema.fields 
                        if isinstance(f.dataType, NumericType) and f.name != target_col]
    
    if not feature_cols:
        return {"error": "No numeric feature columns available"}
    
    ml_df = df.select(*feature_cols, target_col).dropna()
    if ml_df.count() == 0:
        return {"error": "No data after dropping NA"}
    
    # Index target if string
    target_is_string = isinstance(df.schema[target_col].dataType, StringType)
    
    stages = []
    label_col = target_col
    
    if target_is_string:
        indexer = StringIndexer(inputCol=target_col, outputCol="label", handleInvalid="skip")
        stages.append(indexer)
        label_col = "label"
    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    stages.append(assembler)
    
    lr = LogisticRegression(featuresCol="features", labelCol=label_col, maxIter=20)
    stages.append(lr)
    
    pipeline = Pipeline(stages=stages)
    
    train, test = ml_df.randomSplit([1-test_frac, test_frac], seed=seed)
    model = pipeline.fit(train)
    predictions = model.transform(test)
    
    # Evaluate
    evaluator_acc = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="accuracy")
    evaluator_f1 = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="f1")
    evaluator_precision = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="weightedPrecision")
    evaluator_recall = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction", metricName="weightedRecall")
    
    accuracy = evaluator_acc.evaluate(predictions)
    f1 = evaluator_f1.evaluate(predictions)
    precision = evaluator_precision.evaluate(predictions)
    recall = evaluator_recall.evaluate(predictions)
    
    sample_preds = predictions.select(target_col, "prediction", "probability").limit(100).toPandas().to_dict(orient="records")
    
    return {
        "algorithm": "Logistic Regression",
        "type": "supervised",
        "target": target_col,
        "features": feature_cols,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "f1_score": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4)
        },
        "sample_predictions": sample_preds
    }


def run_fpgrowth(df: DataFrame,
                 min_support: float = 0.2,
                 min_confidence: float = 0.5) -> Dict[str, Any]:
    """Task 3: FP-Growth frequent pattern mining."""
    cat_cols = [f.name for f in df.schema.fields
                if isinstance(f.dataType, StringType) and f.name.lower() not in ("id", "customer_id")][:3]
    num_cols = [f.name for f in df.schema.fields
                if isinstance(f.dataType, NumericType) and f.name.lower() not in ("id", "customer_id", "index")][:3]

    if not cat_cols and not num_cols:
        return {"error": "No suitable columns for FP-Growth"}

    item_exprs = []
    for c in cat_cols:
        item_exprs.append(
            F.when(F.col(c).isNotNull(), F.concat(F.lit(f"{c}="), F.col(c).cast("string"))).otherwise(F.lit(""))
        )

    for c in num_cols:
        median_vals = df.approxQuantile(c, [0.5], 0.01)
        median_val = median_vals[0] if median_vals else None
        if median_val is None:
            continue
        item_exprs.append(
            F.when(F.col(c) >= F.lit(float(median_val)), F.lit(f"{c}_high")).otherwise(F.lit(f"{c}_low"))
        )

    if not item_exprs:
        return {"error": "Could not create item expressions"}

    items_df = df.select(
        F.array_distinct(F.array_remove(F.array(*item_exprs), F.lit(""))).alias("items")
    )
    items_df = items_df.filter(F.size(F.col("items")) > 0)

    fp = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence)
    fp_model = fp.fit(items_df)

    freq_items = fp_model.freqItemsets.toPandas().to_dict(orient="records")
    assoc_rules = fp_model.associationRules.toPandas().to_dict(orient="records")

    return {
        "algorithm": "FP-Growth",
        "type": "pattern_mining",
        "min_support": min_support,
        "min_confidence": min_confidence,
        "frequent_itemsets": freq_items[:50],
        "association_rules": assoc_rules[:50]
    }


def run_isotonic_regression(df: DataFrame,
                            target_col: str,
                            feature_col: str = None,
                            test_frac: float = 0.3,
                            seed: int = 42) -> Dict[str, Any]:

    base_result = {
        "algorithm": "Isotonic Regression",
        "type": "supervised"
    }

    if target_col not in df.columns:
        return {
            **base_result,
            "error": f"Target column '{target_col}' not found"
        }

    num_cols = [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, NumericType)
        and f.name != target_col
    ]

    if not num_cols:
        return {**base_result, "error": "No numeric feature columns"}

    target_is_numeric = isinstance(
        df.schema[target_col].dataType, NumericType
    )

    if target_is_numeric:
        base = df.withColumn(
            "_iso_label",
            F.col(target_col).cast("double")
        )
        label_note = "numeric target"
    else:
        indexer = StringIndexer(
            inputCol=target_col,
            outputCol="_iso_label",
            handleInvalid="skip"
        )
        base = indexer.fit(df).transform(df)
        base = base.withColumn(
            "_iso_label",
            F.col("_iso_label").cast("double")
        )
        label_note = "categorical target encoded as a numeric label"

    correlations = {}
    valid_features = {}

    # Evaluate each numeric feature independently.
    for col_name in num_cols:
        feature_data = (
            base.select(
                F.col(col_name).cast("double").alias("feature"),
                F.col("_iso_label").alias("label")
            )
            .dropna(subset=["feature", "label"])
        )

        row_count = feature_data.count()

        if row_count < 10:
            continue

        corr = feature_data.stat.corr("feature", "label")

        if corr is not None and not math.isnan(corr):
            correlations[col_name] = corr
            valid_features[col_name] = (feature_data, row_count)

    if not valid_features:
        return {
            **base_result,
            "target": target_col,
            "error": (
                "No numeric feature has at least 10 valid rows "
                "with a valid correlation."
            )
        }

    if feature_col and feature_col in valid_features:
        feat = feature_col
        selection = "user_provided"
    else:
        feat = max(
            correlations,
            key=lambda c: abs(correlations[c])
        )
        selection = "highest_absolute_correlation"

    iso_df, row_count = valid_features[feat]

    train, test = iso_df.randomSplit(
        [1 - test_frac, test_frac],
        seed=seed
    )

    train_count = train.count()
    test_count = test.count()

    if train_count < 5 or test_count < 2:
        return {
            **base_result,
            "target": target_col,
            "feature": feat,
            "error": (
                f"Not enough train/test rows after split "
                f"(train={train_count}, test={test_count})"
            )
        }

    ir = IsotonicRegression(
        featuresCol="feature",
        labelCol="label",
        isotonic=True
    )

    model = ir.fit(train)

    predictions = model.transform(test).dropna(
        subset=["prediction", "label"]
    )

    pred_count = predictions.count()

    if pred_count == 0:
        return {
            **base_result,
            "target": target_col,
            "feature": feat,
            "error": "No valid predictions produced"
        }

    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="rmse"
    )
    rmse = evaluator.evaluate(predictions)

    evaluator_r2 = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="r2"
    )
    r2 = evaluator_r2.evaluate(predictions)

    sample_preds = (
        predictions.select("label", "prediction")
        .limit(100)
        .toPandas()
        .to_dict(orient="records")
    )

    return {
        **base_result,
        "target": target_col,
        "target_encoding": label_note,
        "feature": feat,
        "feature_selection": selection,
        "feature_correlation": round(correlations[feat], 4),
        "metrics": {
            "rmse": round(rmse, 4),
            "r2": round(r2, 4)
        },
        "rows_used": row_count,
        "note": (
            "Single-feature monotonic fit; low R2 is expected "
            "and is not a full-model score."
        ),
        "sample_predictions": sample_preds
    }


def evaluate_performance(spark: SparkSession,
                         data_path: str,
                         task_fn,
                         task_args: tuple = (),
                         task_kwargs: dict = None,
                         core_configs: List[int] = None,
                         runs_per_config: int = 3) -> Dict[str, Any]:
    """
    Measure execution time under different Spark parallelism settings.
    Note: on local[*] this changes shuffle partitions/parallelism on one machine.
    It does not represent a real multi-node cluster unless run on a cluster master.
    """
    if core_configs is None:
        core_configs = [1, 2, 4, 8]
    if task_kwargs is None:
        task_kwargs = {}

    df = load_dataset(spark, data_path)
    df.cache()
    df.count()

    results = []
    baseline_time = None

    for cores in core_configs:
        spark.conf.set("spark.sql.shuffle.partitions", str(max(1, cores * 2)))
        spark.conf.set("spark.default.parallelism", str(max(1, cores * 2)))

        times = []
        for _ in range(runs_per_config):
            start = time.perf_counter()
            task_fn(spark, df, *task_args, **task_kwargs)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        median_time = sorted(times)[len(times) // 2] if len(times) % 2 == 1 else (sorted(times)[len(times)//2 - 1] + sorted(times)[len(times)//2]) / 2

        if baseline_time is None:
            baseline_time = avg_time

        speedup = baseline_time / avg_time if avg_time > 0 else 0
        efficiency = (speedup / cores) if cores > 0 else 0

        results.append({
            "parallelism_level": cores,
            "cores": cores,
            "avg_time_sec": round(avg_time, 3),
            "median_time_sec": round(median_time, 3),
            "min_time_sec": round(min_time, 3),
            "max_time_sec": round(max_time, 3),
            "speedup": round(speedup, 3),
            "efficiency": round(efficiency, 3),
            "efficiency_pct": round(efficiency * 100, 1),
            "individual_runs_sec": [round(t, 3) for t in times]
        })

    df.unpersist()

    return {
        "mode": "local_parallelism_settings",
        "note": "Measured on a single Spark session (local[*]) by changing shuffle partitions/parallelism. This is not a real multi-node worker cluster measurement.",
        "runs_per_config": runs_per_config,
        "baseline_time_sec": round(baseline_time, 3) if baseline_time else None,
        "configurations": results
    }


# ============================================================
# Results Persistence
# ============================================================
def save_results_local(results: Dict[str, Any], output_dir: str, job_id: str) -> str:
    """Save results to local JSON file."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    file_path = Path(output_dir) / f"results_{job_id}.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    return str(file_path)


def save_results_firebase(results: Dict[str, Any], job_id: str, 
                          firebase_cred_path: str = None,
                          database_url: str = None) -> bool:
    """Save results to Firebase Realtime Database."""
    try:
        import firebase_admin
        from firebase_admin import credentials, db
        
        if not firebase_admin._apps:
            if firebase_cred_path and Path(firebase_cred_path).exists():
                cred = credentials.Certificate(firebase_cred_path)
                firebase_admin.initialize_app(cred, {'databaseURL': database_url})
            else:
                return False
        
        ref = db.reference(f'jobs/{job_id}')
        ref.set(results)
        return True
    except Exception as e:
        print(f"Firebase save failed: {e}")
        return False



def normalize_target_column(df: DataFrame, target_column: Optional[str]) -> Optional[str]:
    if target_column is None:
        candidates = ["purchased", "target", "label", "class", "outcome", "y"]
        return next((c for c in candidates if c in df.columns), None)

    cleaned = str(target_column).strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[1].strip()
    cleaned = cleaned.strip().strip('"').strip("'")
    if cleaned in df.columns:
        return cleaned

    lowered = cleaned.lower()
    for c in df.columns:
        if c.lower() == lowered:
            return c
    return cleaned


def update_job_history(output_dir: str, record: Dict[str, Any]) -> str:
    history_path = Path(output_dir) / "job_history.json"
    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if not isinstance(history, list):
                history = []
        except Exception:
            history = []
    history = [h for h in history if h.get("job_id") != record.get("job_id")]
    history.insert(0, record)
    history_path.write_text(json.dumps(history[:100], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(history_path)

# ============================================================
# Main Orchestration Function
# ============================================================
def run_full_pipeline(spark: SparkSession,
                      data_path: str,
                      output_dir: str,
                      target_column: str = None,
                      firebase_cred: str = None,
                      firebase_url: str = None,
                      run_performance: bool = True) -> Dict[str, Any]:
    """
    Execute complete pipeline: load -> quality -> clean -> analytics -> ML -> performance -> save.
    Returns consolidated results dictionary.
    """
    job_id = str(uuid.uuid4())[:8]
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_perf = time.perf_counter()

    results = {
        "job_id": job_id,
        "job_name": "full_pipeline",
        "start_time": start_time,
        "data_path": data_path,
        "status": "running",
        "steps": {}
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    update_job_history(output_dir, {
        "job_id": job_id,
        "job_name": "full_pipeline",
        "status": "running",
        "start_time": start_time,
        "end_time": None,
        "duration_sec": None,
        "data_path": data_path,
        "error": None
    })

    try:
        df = load_dataset(spark, data_path)
        info = get_dataset_info(df)
        quality = calculate_quality_metrics(df)
        results["steps"]["load"] = {"info": info, "quality_metrics": quality}

        cleaned_df, clean_stats = clean_data(df)
        results["steps"]["cleaning"] = clean_stats

        analytics = run_spark_sql_analytics(cleaned_df, spark)
        results["steps"]["analytics"] = analytics

        ml_results = []
        target_column = normalize_target_column(cleaned_df, target_column)
        results["target_column"] = target_column

        numeric_cols = [f.name for f in cleaned_df.schema.fields if isinstance(f.dataType, NumericType)]

        try:
            if len(numeric_cols) >= 2:
                ml_results.append(run_kmeans_clustering(cleaned_df, numeric_cols))
            else:
                ml_results.append({"algorithm": "K-Means Clustering", "type": "unsupervised", "error": "Need at least 2 numeric columns"})
        except Exception as e:
            ml_results.append({"algorithm": "K-Means Clustering", "type": "unsupervised", "error": str(e)})

        try:
            if target_column and target_column in cleaned_df.columns:
                if target_column in numeric_cols:
                    ml_results.append(run_linear_regression(cleaned_df, target_column,
                                                            [c for c in numeric_cols if c != target_column]))
                else:
                    lr_features = [c for c in numeric_cols if c != target_column]
                    if lr_features:
                        all_features = run_logistic_regression(cleaned_df, target_column, lr_features)
                        all_features["feature_set"] = "all_numeric_features"
                        ml_results.append(all_features)

                        if "duration" in lr_features:
                            no_duration = [c for c in lr_features if c != "duration"]
                            if no_duration:
                                without_duration = run_logistic_regression(cleaned_df, target_column, no_duration)
                                without_duration["feature_set"] = "without_duration"
                                ml_results.append(without_duration)
                    else:
                        ml_results.append({"algorithm": "Logistic Regression", "type": "supervised", "error": "No numeric features available"})
            else:
                ml_results.append({"algorithm": "Supervised Model", "type": "supervised", "error": f"Target column '{target_column}' not found"})
        except Exception as e:
            ml_results.append({"algorithm": "Supervised Model", "type": "supervised", "error": str(e)})

        try:
            ml_results.append(run_fpgrowth(cleaned_df))
        except Exception as e:
            ml_results.append({"algorithm": "FP-Growth", "type": "pattern_mining", "error": str(e)})

        try:
            if target_column and target_column in cleaned_df.columns:
                ml_results.append(run_isotonic_regression(cleaned_df, target_column))
            elif numeric_cols:
                iso_target = numeric_cols[-1]
                iso_features = [c for c in numeric_cols if c != iso_target]
                if iso_features:
                    ml_results.append(run_isotonic_regression(cleaned_df, iso_target, iso_features[0]))
                else:
                    ml_results.append({"algorithm": "Isotonic Regression", "type": "supervised", "error": "Not enough numeric columns"})
            else:
                ml_results.append({"algorithm": "Isotonic Regression", "type": "supervised", "error": "No numeric columns"})
        except Exception as e:
            ml_results.append({"algorithm": "Isotonic Regression", "type": "supervised", "error": str(e)})

        results["steps"]["machine_learning"] = ml_results

        if run_performance:
            try:
                if target_column and target_column in cleaned_df.columns:
                    perf_target = target_column
                else:
                    perf_target = numeric_cols[-1] if numeric_cols else None

                if perf_target and perf_target in numeric_cols:
                    perf_features = [c for c in numeric_cols if c != perf_target]
                    perf_task = lambda sp, d, *a, **kw: run_linear_regression(d, perf_target, *a, **kw)
                elif perf_target and perf_target not in numeric_cols:
                    perf_features = [c for c in numeric_cols if c != perf_target]
                    perf_task = lambda sp, d, *a, **kw: run_logistic_regression(d, perf_target, *a, **kw)
                else:
                    perf_features = []
                    perf_task = None

                if perf_target and perf_features and perf_task:
                    perf_results = evaluate_performance(
                        spark, data_path, perf_task, task_args=(perf_features,), task_kwargs={}
                    )
                    results["steps"]["performance"] = perf_results
                else:
                    results["steps"]["performance"] = {"error": "No suitable target/features available for performance evaluation"}
            except Exception as e:
                results["steps"]["performance"] = {"error": str(e)}

        task_status = []
        for m in ml_results:
            task_status.append({
                "task": m.get("algorithm", "ML task"),
                "variant": m.get("feature_set"),
                "status": "failed" if m.get("error") else "success",
                "error": m.get("error"),
            })
        if run_performance:
            perf_step = results["steps"].get("performance", {})
            task_status.append({
                "task": "Performance evaluation",
                "variant": None,
                "status": "failed" if perf_step.get("error") else "success",
                "error": perf_step.get("error"),
            })
        results["task_status"] = task_status
        has_failures = any(t["status"] == "failed" for t in task_status)
        results["status"] = "completed_with_errors" if has_failures else "completed"
        results["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    except Exception as e:
        results["status"] = "failed"
        results["error"] = str(e)
        results["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    results["duration_sec"] = round(time.perf_counter() - start_perf, 3)

    local_path = save_results_local(results, output_dir, job_id)
    results["local_results_path"] = local_path

    if firebase_cred and firebase_url:
        firebase_ok = save_results_firebase(results, job_id, firebase_cred, firebase_url)
        results["firebase_saved"] = firebase_ok

    task_status = results.get("task_status", [])
    update_job_history(output_dir, {
        "job_id": job_id,
        "job_name": "full_pipeline",
        "status": results["status"],
        "start_time": results.get("start_time"),
        "end_time": results.get("end_time"),
        "duration_sec": results.get("duration_sec"),
        "data_path": data_path,
        "target_column": results.get("target_column"),
        "tasks_succeeded": sum(1 for t in task_status if t.get("status") == "success"),
        "tasks_failed": sum(1 for t in task_status if t.get("status") == "failed"),
        "error": results.get("error")
    })

    return results