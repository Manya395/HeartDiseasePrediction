# ---------------------------------------------------------
# Heart Disease Prediction – GBT (Safe Tuned Version)
# ---------------------------------------------------------

from pyspark.sql import SparkSession
from pyspark.sql.functions import round, col, when, avg, count
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

# NEW IMPORTS for graphs
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve
from pyspark.ml.functions import vector_to_array
import matplotlib


# ---------------------------------------------------------
# 1. Start Spark Session
# ---------------------------------------------------------
spark = SparkSession.builder \
    .appName("HeartDisease_GBT_Model_Safe") \
    .getOrCreate()

# ---------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------
df = spark.read.csv(
    "data/cardio_train.csv",
    header=True,
    sep=";",
    inferSchema=True
)

print("Data loaded:")
df.show(5)
df.printSchema()

# ---------------------------------------------------------
# 3. Cleaning
# ---------------------------------------------------------
df = df.drop("id")

df = df.withColumn("age", round(col("age") / 365))

df = df.withColumn(
    "ap_hi",
    when(col("ap_hi") < 80, 80)
    .when(col("ap_hi") > 240, 240)
    .otherwise(col("ap_hi"))
)

df = df.withColumn(
    "ap_lo",
    when(col("ap_lo") < 40, 40)
    .when(col("ap_lo") > 140, 140)
    .otherwise(col("ap_lo"))
)

print("\nAfter cleaning:")
df.select("age", "ap_hi", "ap_lo").show(5)


# ---------------------------------------------------------
# 4A. RDD OPERATIONS (BDA Requirement)
# ---------------------------------------------------------
print("\n================ RDD OPERATIONS ================")

rdd = df.rdd

# 1. Count
record_count = rdd.count()
print("Total records in RDD =", record_count)

# 2. Map Operation – extract ages
ages_rdd = rdd.map(lambda row: row["age"])
print("Sample ages:", ages_rdd.take(5))

# 3. Filter – age > 50
above_50 = ages_rdd.filter(lambda age: age > 50)
print("People above 50 (sample):", above_50.take(5))

# 4. Reduce – sum of ages
total_age = ages_rdd.reduce(lambda a, b: a + b)
print("Total age =", total_age)

# 5. Key-Value RDD – gender count
gender_kv = rdd.map(lambda row: (row["gender"], 1))
gender_count = gender_kv.reduceByKey(lambda a, b: a + b).collect()
print("Gender Count =", gender_count)

# 6. Compute average age
avg_age = total_age / record_count
print("Average age =", avg_age)


# ---------------------------------------------------------
# 4B. DATAFRAME OPERATIONS (groupBy, agg)
# ---------------------------------------------------------
print("\n================ DATAFRAME OPERATIONS ================")

print("People count by cholesterol level:")
df.groupBy("cholesterol").count().show()

print("Average blood pressure by cardio:")
df.groupBy("cardio").agg(avg("ap_hi").alias("avg_sbp")).show()


# ---------------------------------------------------------
# 5. Feature Columns
# ---------------------------------------------------------
feature_cols = [
    "age", "gender", "height", "weight",
    "ap_hi", "ap_lo", "cholesterol", "gluc",
    "smoke", "alco", "active"
]

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)

df_vec = assembler.transform(df).select("features", "cardio")

# ---------------------------------------------------------
# 6. Standardization
# ---------------------------------------------------------
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures",
    withStd=True,
    withMean=False
)

scaler_model = scaler.fit(df_vec)
df_ml = scaler_model.transform(df_vec).select("scaledFeatures", "cardio")

# ---------------------------------------------------------
# 7. Train/Test Split
# ---------------------------------------------------------
train, test = df_ml.randomSplit([0.8, 0.2], seed=42)

print("Train rows:", train.count())
print("Test rows:", test.count())

# ---------------------------------------------------------
# 8. GBT Model
# ---------------------------------------------------------
gbt = GBTClassifier(
    labelCol="cardio",
    featuresCol="scaledFeatures",
    maxIter=80,
    maxDepth=5,
    seed=42
)

model = gbt.fit(train)
print("GBT training complete!")

# ---------------------------------------------------------
# 9. Predictions & AUC
# ---------------------------------------------------------
predictions = model.transform(test)

evaluator = BinaryClassificationEvaluator(
    labelCol="cardio",
    rawPredictionCol="rawPrediction"
)

auc = evaluator.evaluate(predictions)
print("\nAUC =", auc)


# ---------------------------------------------------------
# 9B. ROC Curve Plot
# ---------------------------------------------------------
prob_df = predictions.select(
    vector_to_array("probability").alias("prob_arr"),
    col("cardio").cast("int").alias("label")
)

pdf = prob_df.select(
    col("prob_arr")[1].alias("score"),
    col("label")
).toPandas()

fpr, tpr, thresholds = roc_curve(pdf["label"], pdf["score"])

plt.figure()
plt.plot(fpr, tpr, label=f"GBT (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.title("ROC Curve – Heart Disease GBT")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("output/roc_curve.png")


# ---------------------------------------------------------
# 10. Accuracy
# ---------------------------------------------------------
accuracy_eval = MulticlassClassificationEvaluator(
    labelCol="cardio",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = accuracy_eval.evaluate(predictions)
print("Accuracy =", accuracy)


# ---------------------------------------------------------
# 11. Feature Importance Graph
# ---------------------------------------------------------
importances = model.featureImportances
importance_list = list(zip(feature_cols, importances))

sorted_importances = sorted(importance_list, key=lambda x: -x[1])
feat_names = [x[0] for x in sorted_importances]
feat_scores = [x[1] for x in sorted_importances]

plt.figure()
plt.barh(feat_names, feat_scores)
plt.gca().invert_yaxis()
plt.title("Feature Importance – GBT Model")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png")


# ---------------------------------------------------------
# 12. Stop Spark
# ---------------------------------------------------------
spark.stop()
