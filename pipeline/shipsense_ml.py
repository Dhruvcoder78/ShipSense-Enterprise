from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import json
import os

# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("ShipSense_Enterprise_ML")
    .config("spark.cassandra.connection.host", "127.0.0.1")
    # Re-enable Java SecurityManager for Spark/Hadoop on newer JDKs
    .config("spark.driver.extraJavaOptions", "-Djava.security.manager=allow")
    .config("spark.executor.extraJavaOptions", "-Djava.security.manager=allow")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# Restored: Reading the massive raw dataset directly from the Hadoop Distributed File System (HDFS)
print(">>> Loading Data from Hadoop Distributed File System (HDFS)...")
hdfs_path = "hdfs://127.0.0.1:9000/shipsense/raw_data/DataCoSupplyChainDataset.csv"
raw_data = spark.read.csv(hdfs_path, header=True, inferSchema=True)

data = raw_data.select(
    col("Order Id").cast("string").alias("order_id"),
    col("Order Region").alias("order_region"),
    col("Shipping Mode").alias("shipping_mode"),
    col("Category Name").alias("category"),
    col("Order Item Quantity").cast("double").alias("quantity"),
    col("Product Price").cast("double").alias("price"),
    col("Days for shipment (scheduled)").cast("integer").alias("scheduled_shipping_days"),
    col("Days for shipping (real)").cast("integer").alias("actual_shipping_days"),
    col("Late_delivery_risk").cast("integer").alias("label")
).dropna()

# 2. Feature Engineering
indexers = [StringIndexer(inputCol=c, outputCol=c+"_idx", handleInvalid="keep") for c in ["order_region", "shipping_mode", "category"]]
encoders = [OneHotEncoder(inputCol=c+"_idx", outputCol=c+"_vec") for c in ["order_region", "shipping_mode", "category"]]
assembler = VectorAssembler(
    inputCols=["order_region_vec", "shipping_mode_vec", "category_vec", "quantity", "price", "scheduled_shipping_days", "actual_shipping_days"],
    outputCol="raw_features"
)
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False)

train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

# 3. Train 3 Models
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
dt = DecisionTreeClassifier(featuresCol="features", labelCol="label", maxDepth=4)
rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=20, maxDepth=5)

pipeline_lr = Pipeline(stages=indexers + encoders + [assembler, scaler, lr]).fit(train_data)
pipeline_dt = Pipeline(stages=indexers + encoders + [assembler, scaler, dt]).fit(train_data)
pipeline_rf = Pipeline(stages=indexers + encoders + [assembler, scaler, rf]).fit(train_data)

# 4. Evaluate & Print Leaderboard (ROC-AUC + Accuracy)
evaluator_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")

print("\n🔥 MODEL ACCURACY LEADERBOARD 🔥")

pred_lr = pipeline_lr.transform(test_data)
pred_dt = pipeline_dt.transform(test_data)
pred_rf = pipeline_rf.transform(test_data)

lr_auc = evaluator_roc.evaluate(pred_lr)
dt_auc = evaluator_roc.evaluate(pred_dt)
rf_auc = evaluator_roc.evaluate(pred_rf)

lr_acc = evaluator_acc.evaluate(pred_lr)
dt_acc = evaluator_acc.evaluate(pred_dt)
rf_acc = evaluator_acc.evaluate(pred_rf)

print(f"Logistic Regression : AUC={lr_auc * 100:.2f}% · Accuracy={lr_acc * 100:.2f}%")
print(f"Decision Tree       : AUC={dt_auc * 100:.2f}% · Accuracy={dt_acc * 100:.2f}%")
print(f"Random Forest       : AUC={rf_auc * 100:.2f}% · Accuracy={rf_acc * 100:.2f}%\n")

# Persist metrics to a JSON file for the frontend/backend to consume
metrics = {
    "logistic_regression": {
        "auc": lr_auc,
        "accuracy": lr_acc,
    },
    "decision_tree": {
        "auc": dt_auc,
        "accuracy": dt_acc,
    },
    "random_forest": {
        "auc": rf_auc,
        "accuracy": rf_acc,
    },
}

metrics_dir = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(metrics_dir, exist_ok=True)
metrics_path = os.path.join(metrics_dir, "model_metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

# 5. Save best model (Random Forest) to Cassandra
print(">>> Saving to Database...")
best_preds = pipeline_rf.transform(test_data)
final_output = best_preds.select(
    "order_id", "order_region", "shipping_mode", "category", "quantity", "price",
    "scheduled_shipping_days", "actual_shipping_days", col("prediction").cast("float")
)
final_output.write.format("org.apache.spark.sql.cassandra").mode("append").options(table="delay_predictions", keyspace="shipsense").save()
print(">>> SUCCESS! Database populated and metrics exported.")