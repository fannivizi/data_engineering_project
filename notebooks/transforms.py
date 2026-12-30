"""Transformations of the Lab 08 taxi-weather pipeline.

Every function takes DataFrames and returns a DataFrame (or a list of problems),
so it can be tested with a few hand-made rows.
"""
from datetime import date

from pyspark.sql import DataFrame, SparkSession, Window, functions as F


def flag_trips(trips: DataFrame, start: str, end: str) -> DataFrame:
    """Add reject_reason: NULL for a valid trip, otherwise the first rule that the trip breaks."""
    reason = (
        F.when(F.col("started_at") >= F.col("ended_at"), "start time before end time")
        .when(~F.to_date("started_at").between(start, end), "outside the period")
        .when(F.col("ride_id").isNull(), "missing ride id")
        .when(~F.col("member_casual").isin("member", "casual"), "invalid member_casual")
        .when(~F.col("rideable_type").isin("electric_bike", "classic_bike"), "invalid rideable_type")
    )
    return trips.withColumn("reject_reason", reason)


def read_weather(spark: SparkSession, path: str) -> DataFrame:
    """One row per day and landed file, from Open-Meteo JSON responses with daily arrays."""
    raw = (spark.read.option("multiLine", True).json(path)
           .withColumn("source_file", F.col("_metadata.file_name"))
           .withColumn("landed_at", F.col("_metadata.file_modification_time")))
    days = F.arrays_zip("daily.time", "daily.precipitation_sum", "daily.snowfall_sum",
                        "daily.temperature_2m_max", "daily.temperature_2m_min")
    return (raw.select("source_file", "landed_at", F.explode(days).alias("d"))
               .select(F.to_date("d.time").alias("date"),
                       F.col("d.precipitation_sum").alias("precipitation_mm"),
                       F.col("d.snowfall_sum").alias("snowfall_cm"),
                       F.col("d.temperature_2m_max").alias("temp_max_c"),
                       F.col("d.temperature_2m_min").alias("temp_min_c"),
                       "source_file", "landed_at"))


def latest_weather(weather: DataFrame) -> DataFrame:
    """Keep one row per date: the row from the file that landed last."""
    latest_first = Window.partitionBy("date").orderBy(F.col("landed_at").desc())
    return (weather.withColumn("rank", F.row_number().over(latest_first))
                   .filter("rank = 1")
                   .drop("rank"))


def daily_trips(trips: DataFrame) -> DataFrame:
    return (trips.groupBy(F.col("started_at").alias("date"))
                 .agg(F.count("*").alias("trip_count"),
                      F.count_if(F.col("member_casual") == "member").alias("member_trips"),
                      F.count_if(F.col("member_casual") == "casual").alias("casual_trips"),
                      F.round(F.avg("duration_min"), 2).alias("avg_duration_min"))
    )


def add_weather(daily: DataFrame, weather: DataFrame) -> DataFrame:
    """Add the weather of the same day; the left join keeps a day without weather visible."""
    return daily.join(weather.drop("source_file", "landed_at"), on="date", how="left")


def quality_problems(curated: DataFrame, start: str, end: str) -> list:
    """Hard rules for the data product. An empty list means that it can be published."""
    problems = []
    expected_days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    rows = curated.count()
    dates = curated.select("date").distinct().count()
    if rows != dates:
        problems.append(f"duplicate dates: {rows - dates}")
    if dates != expected_days:
        problems.append(f"dates: {dates} instead of {expected_days}")
    no_weather = curated.filter("precipitation_mm IS NULL").count()
    if no_weather:
        problems.append(f"days without weather: {no_weather}")
    return problems