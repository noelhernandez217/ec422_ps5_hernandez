# install.packages(c("glmnet", "ranger", "xgboost", "pROC", "fredr"))
# run this install ONCE

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# Part 2 - Penalized Regression: Forecasting Unemployment with 121 Predictors

# 2.1a.

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]


y[0:10]
y_train[1:10] # y_train contains the shifted y_values
y_val[1:10] 

length(y_train)
length(y_val)
# 237 months in training and 120 months in validation

# 2.1b.

training_mean <- mean(y_train)
validation_mean <- mean(y_val)
glue("Training mean: {training_mean}")
glue("Validation mean: {validation_mean}")

# 2.2. Choose \(\lambda\) on a Validation Sample

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# 2.3. Which Variables Does the Lasso Select?

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)


# colnames(fm)

glue("Total full column names: {length(colnames(fm))-1}") # subtracting -1 for date column
glue("Total columns kept in the model: {nrow(kept)}")

betas <- kept 
betas |> mutate(abs_beta = abs(kept$beta)) |> arrange(desc(abs_beta))
betas



