# --------------------------
# Lasso逻辑回归
# --------------------------
library(rsample)
setwd("E:/桌面/学习/mimic数据库学习/机器学习/正式实验")
library(ElemStatLearn) #contains the data
library(car) #package to calculate Variance Inflation Factor
library(corrplot) #correlation plots
library(leaps) #best subsets regression最优子集
library(glmnet) #allows ridge regression, LASSO and elastic net岭回归和LASSO，需要数据储存在矩阵中
library(caret) #this will help identify the appropriate parameters
data1 <- read.csv("train_set.csv")
x <- as.matrix(data1[, 2:68])#制造矩阵
y <- data1[, 1]
# 设置family = "binomial"处理二元结果
# alpha=1 表示Lasso回归
set.seed(12345)
lasso_model <- cv.glmnet(
  x = x, 
  y = y,
  family = "binomial",  # 关键：指定为二元分类
  alpha = 1,            # Lasso回归
  type.measure = "class", # 使用分类错误率作为评估标准
  nfolds = 10           # 10折交叉验证
)

# --------------------------
# 结果分析
# --------------------------
# 1. 可视化交叉验证结果
# 提取交叉验证结果的关键数据
log_lambdas <- log(lasso_model$lambda)
cvm_values <- lasso_model$cvm  # 交叉验证误差均值
cvsd_values <- lasso_model$cvsd  # 交叉验证误差标准差

# 计算合理的坐标轴范围
# 横轴范围：覆盖所有log(lambda)，但扩展5%的边界
x_range <- range(log_lambdas)
x_padding <- diff(x_range) * 0.05
x_lim <- c(x_range[1] - x_padding, x_range[2] + x_padding)

# 纵轴范围：从最小值减去一个标准差到最大值加上一个标准差
y_range <- range(c(cvm_values - cvsd_values, cvm_values + cvsd_values))
y_padding <- diff(y_range) * 0.8
y_lim <- c(y_range[1] - y_padding, y_range[2] + y_padding)

# 创建更顺滑的曲线图
par(mar = c(5, 5, 4, 2) + 0.1)  # 增加边距

plot(lasso_model,
     xlim = x_lim,  # 设置横轴范围
     ylim = y_lim,  # 设置纵轴范围
     xlab = expression(log(lambda)), 
     ylab = "Misclassification Error",
     cex.lab = 1.2,
     cex.axis = 1.1,
     lwd = 2,
     col = "navy",
     pch = 20,      # 添加数据点标记
     cex = 0.8)     # 点的大小


# 添加最佳lambda标记
abline(v = log(lasso_model$lambda.min), lty = 2, col = "red", lwd = 1.8)
abline(v = log(lasso_model$lambda.1se), lty = 3, col = "blue", lwd = 1.8)

# 添加误差线（使曲线更完整）
arrows(x0 = log_lambdas, 
       y0 = cvm_values - cvsd_values,
       x1 = log_lambdas,
       y1 = cvm_values + cvsd_values,
       length = 0.02, angle = 90, code = 3, 
       col = "gray60", lwd = 0.8)

# 添加平滑曲线（使曲线更顺滑）
smooth_line <- smooth.spline(log_lambdas, cvm_values, spar = 0.6)
lines(smooth_line, col = "darkorange", lwd = 2.5, lty = 1)

# 添加图例
legend("topright", 
       legend = c( "lambda.min", "lambda.1se"),
       col = c( "red", "blue"),
       lty = c( 2, 3),
       lwd = c(1.8, 1.8),
       bty = "n",
       cex = 0.9)

# 添加网格
grid(col = "lightgray", lty = "dotted")

# 添加数据点标记
points(log_lambdas, cvm_values, pch = 20, col = "navy", cex = 0.8)

# 添加关键点标注
# 添加关键点标注（带位置微调）
# 计算偏移量
x_offset <- diff(range(log_lambdas)) * 0.02  # 水平偏移量（2%的x轴范围）
y_offset <- diff(range(cvm_values)) * 0.05   # 垂直偏移量（5%的y轴范围）

# λ.min标注（红色）
text(
  x = log(lasso_model$lambda.min) + x_offset,  # 向右微调
  y = min(cvm_values) - y_offset,              # 向下微调
  labels = paste0("λ.min = ", round(lasso_model$lambda.min, 4)),
  pos = 4,  # 文本在点的右侧
  col = "red",
  cex = 0.9
)

# λ.1se标注（蓝色）
text(
  x = log(lasso_model$lambda.1se) + x_offset,  # 向右微调
  y = min(cvm_values) - 2.5 * y_offset,        # 更大幅度向下微调
  labels = paste0("λ.1se = ", round(lasso_model$lambda.1se, 4)),
  pos = 4,  # 文本在点的右侧
  col = "blue",
  cex = 0.9
)

# 2. 选择最佳lambda值
lambda_min <- lasso_model$lambda.min  # 最小分类错误率对应的lambda
lambda_1se <- lasso_model$lambda.1se  # 1个标准误内的最简模型

cat("最小分类错误率的lambda:", round(lambda_min, 4), "\n")
cat("1SE规则选择的lambda:", round(lambda_1se, 4), "(更简单的模型)\n")

# 3. 提取使用lambda_1se的模型系数
best_model <- glmnet(
  x = x, 
  y = y, 
  family = "binomial",
  alpha = 1,
  lambda = lambda_1se
)

# 获取非零系数
coef_results <- coef(best_model, s = lambda_1se)

nonzero_coef <- coef_results[coef_results[,1] != 0, ]

cat("\n选择的变量及其系数:\n")
print(nonzero_coef)

# 4. 创建系数数据框用于绘图
coef_df <- data.frame(
  Variable = rownames(coef_results)[-1],  # 排除截距
  Coefficient = coef_results[-1, 1]      # 排除截距
)

# 筛选非零系数
coef_df <- coef_df[coef_df$Coefficient != 0, ]
write.csv(coef_df,file="LASSO回归系数.csv")
# 5. 可视化所选变量的系数
ggplot(coef_df, aes(x = reorder(Variable, Coefficient), y = Coefficient)) +
  geom_bar(stat = "identity", fill = "steelblue") +
  geom_text(aes(label = round(Coefficient, 2)), hjust = -0.1, size = 3.5) +
  coord_flip() +
  labs(
    title = "Lasso选择的变量及其系数",
    subtitle = paste("Lambda =", round(lambda_1se, 4)),
    x = "变量",
    y = "系数"
  ) +
  theme_minimal()

# 6. 模型性能评估
predicted_probs <- predict(best_model, newx = x, type = "response", s = lambda_1se)
predicted_class <- ifelse(predicted_probs > 0.5, 1, 0)

# 计算准确率
accuracy <- mean(predicted_class == y)
cat("\n模型准确率:", round(accuracy * 100, 2), "%\n")

# 混淆矩阵
confusion_matrix <- table(Actual = y, Predicted = predicted_class)
cat("\n混淆矩阵:\n")
print(confusion_matrix)

# 1. 确保保存了完整的lasso路径模型


# 定义 lambda 格式化函数（保留4位小数）
format_lambda <- function(lambda) {
  sprintf("%.4f", lambda)
}

# 提取 lambda 值
lambda_min <- lasso_model$lambda.min
lambda_1se <- lasso_model$lambda.1se

# 创建带数值的图例标签
legend_min <- paste("Lambda.min:", format_lambda(lambda_min))
legend_1se <- paste("Lambda.1se:", format_lambda(lambda_1se))

# 绘制系数路径
# 注意：cv.glmnet 对象中系数路径存储在 glmnet.fit 中
# 提取 glmnet 模型对象
if ("glmnet.fit" %in% names(lasso_model)) {
  glmnet_model <- lasso_model$glmnet.fit
} else {
  glmnet_model <- lasso_model
}

# 获取系数矩阵 (排除截距)
beta_matrix <- as.matrix(coef(glmnet_model))[-1, ]  # 移除第一行（截距）

# 指定要隐藏的变量名（示例：隐藏 "V5" 变量）
var_to_hide <- "Basophil_Count"  # 替换为你的变量名

# 检查变量是否存在并获取索引
if (var_to_hide %in% rownames(beta_matrix)) {
  hide_index <- which(rownames(beta_matrix) == var_to_hide)
  beta_plot <- beta_matrix[-hide_index, ]  # 移除目标变量
} else {
  warning(paste("Variable", var_to_hide, "not found. Plotting all variables."))
  beta_plot <- beta_matrix
}

# 获取 lambda 值（对数转换）
log_lambda <- log(glmnet_model$lambda)

# 创建系数路径图
matplot(x = log_lambda, y = t(beta_plot), type = "l", lty = 1,
        main = "Lasso Coefficient Path", 
        xlab = "Log Lambda", 
        ylab = "Coefficients",
        col = rainbow(nrow(beta_plot)),  # 为不同变量分配颜色
        xlim = rev(range(log_lambda)))    # 反转 x 轴（与 glmnet 一致）

# 添加垂直线（lambda.min 和 lambda.1se）
abline(v = log(lambda_min), lty = 2, col = "red", lwd = 1.5)
abline(v = log(lambda_1se), lty = 2, col = "blue", lwd = 1.5)

# 添加图例（右下角）
legend("bottomright", 
       legend = c(paste("Lambda.min:", format_lambda(lambda_min)),
                  paste("Lambda.1se:", format_lambda(lambda_1se))),
       lty = 2,
       col = c("red", "blue"),
       cex = 1,
       bty = "n")

# 添加数值标签（可选）
text(x = log(lambda_min), y = max(beta_plot), 
     labels = format_lambda(lambda_min), 
     pos = 2, col = "red", cex = 0.8)
text(x = log(lambda_1se), y = min(beta_plot), 
     labels = format_lambda(lambda_1se), 
     pos = 4, col = "blue", cex = 0.8)
# -------------------------------------------
# 步骤7: 修复后的创建精简数据集代码
# -------------------------------------------
selected_vars <- names(nonzero_coef)[-1] # 排除截距项

# 确保selected_vars存在并有效
if(exists("selected_vars") && length(selected_vars) > 0) {
  # 检查变量是否存在于设计矩阵X中
  missing_vars <- setdiff(selected_vars, colnames(x))
  if(length(missing_vars) > 0) {
    warning("以下变量在设计矩阵中不存在: ", paste(missing_vars, collapse = ", "))
  }
  
  # 检查变量是否存在于原始数据中
  existing_vars <- intersect(selected_vars, colnames(data1))
  
  # 创建包含结果变量和选中原始变量的数据集
  final_data <- data.frame(y = y)
  
  # 添加选中的原始变量
  if(length(existing_vars) > 0) {
    final_data <- cbind(final_data, data1[, existing_vars, drop = FALSE])
    cat("添加原始变量:", paste(existing_vars, collapse = ", "), "\n")
  }
  
  # 添加设计矩阵中独有的变量（主要是哑变量）
  X_only_vars <- setdiff(selected_vars, existing_vars)
  if(length(X_only_vars) > 0) {
    cat("添加设计矩阵特有的哑变量:", paste(X_only_vars, collapse = ", "), "\n")
    final_data <- cbind(final_data, x[, X_only_vars, drop = FALSE])
  }
  
  # 最终确认
  cat("\n成功创建精简数据集! 包含", ncol(final_data), "个变量\n")
  print(head(final_data))
  
} else {
  # 如果没有变量被选中，只保留结果变量
  warning("Lasso未选择任何预测变量! 仅保留结果变量")
  final_data <- data.frame(y = y)
}

# 保存精简数据集
write.csv(final_data, "lasso_selected_data.csv", row.names = FALSE)
#################修图专用
# 1. 计算对应的 lambda 值
target_lambda <- exp(-6)  # 因为 log(lambda) = -8 → lambda = e⁻⁸

# 2. 提取系数 (使用 exact = TRUE 确保精确计算)
coef_matrix <- coef(
  lasso_model, 
  s = target_lambda, 
  exact = TRUE,  # 确保在指定lambda处精确计算
  x = x,         # 需要提供原始数据
  y = y
)

# 3. 转换为可读矩阵格式
coefficients <- as.matrix(coef_matrix)

# 4. 显示结果
print(coefficients)
######################################################
##处理测试集(记得改测试集的结局变量名为y)
testdata <- read.csv("test_set.csv")
read.csv("lasso_selected_data.csv")->traindata
# 处理两个表格，删除只存在于一个表格的列
process_common_columns <- function(d1, d2) {
  # 获取两个表格的列名
  cols_d1 <- names(d1)
  cols_d2 <- names(d2)
  
  # 找出两个表格共有的列
  common_cols <- intersect(cols_d1, cols_d2)
  
  # 找出d1独有的列
  unique_d1 <- setdiff(cols_d1, cols_d2)
  # 找出d2独有的列
  unique_d2 <- setdiff(cols_d2, cols_d1)
  
  # 打印处理信息
  if (length(unique_d1) > 0) {
    message("从d1中删除以下独有列: ", paste(unique_d1, collapse = ", "))
  } else {
    message("d1中没有独有列")
  }
  
  if (length(unique_d2) > 0) {
    message("从d2中删除以下独有列: ", paste(unique_d2, collapse = ", "))
  } else {
    message("d2中没有独有列")
  }
  
  # 保留共有的列
  d1_processed <- d1[, common_cols, drop = FALSE]
  d2_processed <- d2[, common_cols, drop = FALSE]
  
  # 返回处理后的两个表格
  return(list(d1 = d1_processed, d2 = d2_processed))
}
processed_data <- process_common_columns(traindata, testdata)
train_common <- processed_data$d1
test_common <- processed_data$d2
# 保存结果（可选）
write.csv(train_common, "train_final_final.csv", row.names = FALSE)
write.csv(test_common, "test_final_final.csv", row.names = FALSE)
