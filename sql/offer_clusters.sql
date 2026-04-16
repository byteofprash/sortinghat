-- offer_clusters.sql
-- Two-part script executed sequentially by OfferClusteringModel.
-- Part 1: Train BigQuery ML K-Means model on normalised offer features.
-- Part 2: Assign each active offer to its nearest cluster centroid.
--
-- Placeholders: {project_id}, {dataset}, {model_id}, {num_clusters},
--               {max_iterations}, {early_stop}

-- ─── Part 1: Train ──────────────────────────────────────────────────────────
-- Run via OfferClusteringModel.train()

CREATE OR REPLACE MODEL `{project_id}.{dataset}.{model_id}`
OPTIONS (
  model_type         = 'KMEANS',
  num_clusters       = {num_clusters},
  max_iterations     = {max_iterations},
  early_stop         = {early_stop},
  -- Standardise before distance computation so binary category flags and
  -- continuous normalised numerics are on the same scale.
  STANDARDIZE_FEATURES = TRUE
)
AS
SELECT
  -- Continuous normalised features
  discount_value_norm,
  min_spend_norm,
  days_until_expiry_norm,
  historical_redemption_rate,
  -- Discount type one-hot
  is_percentage_discount,
  is_fixed_discount,
  is_free_shipping,
  is_bundle,
  -- Category one-hot
  cat_electronics,
  cat_clothing,
  cat_food,
  cat_home,
  cat_sports,
  cat_beauty
FROM `{project_id}.{dataset}.offer_features`
WHERE is_active = TRUE
;

-- ─── Part 2: Predict / assign clusters ──────────────────────────────────────
-- Run via OfferClusteringModel.predict_clusters()

CREATE OR REPLACE TABLE `{project_id}.{dataset}.offer_clusters` AS
SELECT
  campaign_id,
  centroid_id                                                       AS cluster_id,
  nearest_centroids_distance[SAFE_OFFSET(0)].DISTANCE              AS cluster_distance,
  CURRENT_TIMESTAMP()                                               AS clustered_at
FROM ML.PREDICT(
  MODEL `{project_id}.{dataset}.{model_id}`,
  (
    SELECT
      campaign_id,
      discount_value_norm,
      min_spend_norm,
      days_until_expiry_norm,
      historical_redemption_rate,
      is_percentage_discount,
      is_fixed_discount,
      is_free_shipping,
      is_bundle,
      cat_electronics,
      cat_clothing,
      cat_food,
      cat_home,
      cat_sports,
      cat_beauty
    FROM `{project_id}.{dataset}.offer_features`
    -- Include ALL offers (not just active) so inactive campaigns can still be
    -- assigned a cluster for analytics; is_active filter applied at serving time.
  )
)
