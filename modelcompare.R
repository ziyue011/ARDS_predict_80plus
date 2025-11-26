# 模型机器---R语言tidymodels包机器学习分类与回归模型---二分类---模型比较

library(tidymodels)

# 加载各个模型的评估结果
evalfiles <- list.files("D:/ml_work1/ml", full.names = T)
  lapply(evalfiles, load, .GlobalEnv)

#############################################################

# 各个模型在测试集上的误差指标
eval <- bind_rows(eval_dt,
  eval_rf, eval_xgboost,eval_mlp,eval_rsvm,eval_lightgbm
)
eval
# 平行线图，对比各个图的不同指标大小，在上面的最好
eval %>%
  filter(dataset == "test") %>%
  ggplot(aes(x = .metric, y = .estimate, color = model)) +
  geom_point() +
  geom_line(aes(group = model)) +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 30, hjust = 1))
# 各个模型在测试集上的误差指标表格
eval2 <- eval %>%
  select(-.estimator) %>%
  filter(dataset == "test") %>%
  pivot_wider(names_from = .metric, values_from = .estimate)
eval2#适合放到文章中的表格
# 各个模型在测试集上的误差指标图示，生成AUC对比
write.csv(eval2,file="final.csv")
# 绘图代码
eval2 %>%
  ggplot(aes(x = model, y = roc_auc, fill = model)) +
  geom_col(width = 0.3, show.legend = FALSE) +
  geom_text(aes(label = round(roc_auc, 2)), nudge_y = -0.03) +
  labs(
    x = "Model",       # 设置横轴标题文本
    y = "ROC AUC"      # 设置纵轴标题文本
  ) +
  theme_bw() +
  theme(
    axis.title.x = element_text(size = 14, face = "bold"),  # 加粗横轴标题
    axis.title.y = element_text(size = 14, face = "bold")  # 蓝色纵轴标题
  )

#############################################################

# 各个模型在测试集上的预测概率
predtest <- bind_rows(
  predtest_dt,
  predtest_rf, predtest_xgboost,predtest_mlp,predtest_lightgbm,predtest_rsvm
)
predtest


library(ggplot2)
library(dplyr)
library(yardstick)
library(scales)

# Calculate AUC for each model and add to legend labels
model_data <- predtest %>%
  group_by(model) %>%
  summarise(
    auc = roc_auc_vec(y, .pred_1, event_level = "second")
  ) %>%
  mutate(
    model_label = sprintf("%s (AUC = %.3f)", model, auc)
  )

# Merge labels with original data
roc_data <- predtest %>%
  group_by(model) %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  left_join(model_data, by = "model")

# Create custom color scheme (avoid yellow)
safe_colors <- brewer_pal(palette = "Set1")(9)[c(1:5, 7:9)]

# Generate plot with ENHANCED LEGEND
ggplot(roc_data, aes(x = 1 - specificity, y = sensitivity, 
                     color = model_label, group = model)) +
  geom_path(linewidth = 1) +
  geom_abline(
    slope = 1, intercept = 0, 
    linetype = "dashed", color = "gray40", alpha = 0.7
  ) +
  labs(
    title = "ROC Curves Comparison",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = "Model (AUC)"  # Legend title
  ) +
  scale_color_manual(values = safe_colors) +
  coord_equal() +
  theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    legend.position = c(0.95, 0.05),  # Bottom-right position
    legend.justification = c(1, 0),
    # ENLARGED LEGEND BOX
    legend.background = element_rect(fill = scales::alpha("white", 0.8), 
                                     color = "grey50", linewidth = 0.5),
    legend.title = element_text(face = "bold", size = 12),  # Larger title
    legend.text = element_text(size = 11),                  # Larger text
    legend.key.size = unit(1.5, "lines"),                   # Larger color keys
    legend.key.height = unit(0.9, "cm"),                    # Explicit height
    legend.key.width = unit(1.2, "cm"),                     # Explicit width
    legend.spacing.y = unit(0.5, "cm"),                     # Increased spacing
    panel.grid.minor = element_blank(),
    aspect.ratio = 1
  )
#############################################################阶梯风格ROC
library(ggplot2)
library(dplyr)
library(yardstick)
library(scales)

# 计算各模型AUC并添加到图例标签
model_data <- predtest %>%
  group_by(model) %>%
  summarise(
    auc = roc_auc_vec(y, .pred_1, event_level = "second")
  ) %>%
  mutate(
    model_label = sprintf("%s (AUC = %.3f)", model, auc)
  )

# 创建真正的阶梯状ROC数据
roc_step_data <- predtest %>%
  group_by(model) %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  # 为每个点添加重复点以形成阶梯
  arrange(model, specificity) %>%
  group_by(model) %>%
  mutate(
    # 创建阶梯点：每个点后添加一个垂直移动的点
    step_x = c(1 - specificity, 1 - specificity),
    step_y = c(sensitivity, lead(sensitivity, default = last(sensitivity)))
  ) %>%
  ungroup() %>%
  # 为每个点创建配对索引
  mutate(step_id = rep(seq_len(n()/2), each = 2)) %>%
  arrange(model, step_id) %>%
  # 合并AUC标签
  left_join(model_data, by = "model")

# 创建自定义颜色方案（避免黄色）
safe_colors <- brewer_pal(palette = "Set1")(9)[c(1:5, 7:9)]

# 生成真正的阶梯状ROC曲线图
ggplot(roc_step_data, aes(x = step_x, y = step_y, 
                          color = model_label, group = interaction(model, step_id))) +
  geom_path(linewidth = 1) +  # 使用路径连接配对点
  geom_abline(
    slope = 1, intercept = 0, 
    linetype = "dashed", color = "gray40", alpha = 0.7
  ) +
  labs(
    title = "ROC Curves Comparison (Step Style)",
    x = "1 - Specificity (False Positive Rate)",
    y = "Sensitivity (True Positive Rate)",
    color = "Model (AUC)"
  ) +
  scale_color_manual(values = safe_colors) +
  coord_equal() +
  theme_bw(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    legend.position = c(0.95, 0.05),
    legend.justification = c(1, 0),
    legend.background = element_rect(fill = scales::alpha("white", 0.8), 
                                     color = "grey50", linewidth = 0.5),
    legend.title = element_text(face = "bold", size = 12),
    legend.text = element_text(size = 11),
    legend.key.size = unit(1.5, "lines"),
    legend.key.height = unit(0.9, "cm"),
    legend.key.width = unit(1.2, "cm"),
    legend.spacing.y = unit(0.5, "cm"),
    panel.grid.minor = element_blank(),
    aspect.ratio = 1
  )
############################################################
view(predtest)
# 各个模型在测试集上的预测概率2
predtest2 <- predtest %>%
  select(-.pred_0) %>%
  mutate(id = rep(1:nrow(predtest_rsvm), 6)) %>%#随便一个模型，模型数量
  pivot_wider(names_from = model, values_from = .pred_1)#长数据转化为宽数据
predtest2


# 各个模型在测试集上的校准曲线
# http://topepo.github.io/caret/measuring-performance.html#calibration-curves
cal_obj <- caret::calibration(
  as.formula(paste0("y ~ ", 
                    paste(colnames(predtest2)[4:9], collapse = " + "))),
  data = predtest2,
  class = "1",
  cuts = 11
)
cal_obj$data
plot(cal_obj, type = "b", pch = 16,
     auto.key = list(columns = 3,
                     lines = T,
                     points = T))
cal_obj$data %>%
  filter(Percent != 0) %>%
  ggplot(aes(x = midpoint, y = Percent)) +
  geom_point(color = "brown1") +
  geom_line(color = "brown1") +
  geom_abline(slope = 1, intercept = 0) +
  facet_wrap(~calibModelVar) +
  theme_bw()

##############################

library(PredictABEL)
predtest4 <- predtest2
predtest4$y <- ifelse(predtest4$y == "1", 1, 0)
calall <- data.frame()
for (i in 4:9) {
  cal <- plotCalibration(data = as.data.frame(predtest4),
                         cOutcome = 1,
                         predRisk = predtest4[[i]])
  caldf <- cal$Table_HLtest %>%
    as.data.frame() %>%
    rownames_to_column("pi") %>%
    mutate(model = colnames(predtest4)[i])
  calall <- rbind(calall, caldf)
}
calall %>%
  ggplot(aes(x = meanpred, y = meanobs)) +
  geom_point(color = "brown1") +
  geom_line(color = "brown1") +
  geom_abline(slope = 1, intercept = 0) +
  facet_wrap(~model) +
  theme_bw()

#############################################################
library(dcurves)
# 各个模型在测试集上的DCA
# https://cran.r-project.org/web/packages/dcurves/vignettes/dca.html
dca_obj <- dcurves::dca(
  as.formula(paste0("y ~ ", 
                    paste(colnames(predtest2)[4:6], collapse = " + "))),
  data = predtest2,
  thresholds = seq(0, 1, by = 0.01)
)
plot(dca_obj, smooth = T)

#############################################################

# 各个模型交叉验证的各折指标点线图
evalcv <- bind_rows(
   eval_best_cv5_dt,
  eval_best_cv5_rf, eval_best_cv5_xgboost
)
evalcv

evalcv %>%
  ggplot(aes(x = id, y = .estimate, 
             group = model, color = model)) +
  geom_point() +
  geom_line() +
  scale_y_continuous(limits = c(0.7, 1)) +
  labs(x = "", y = "roc_auc") +
  theme_bw()

# 各个模型交叉验证的指标平均值图(带上下限)
evalcv %>%
  group_by(model) %>%
  sample_n(size = 1) %>%
  ungroup() %>%
  ggplot(aes(x = model, y = mean)) +
  geom_point(size = 2) +
  # geom_line(group = 1) +
  geom_errorbar(aes(ymin = mean-std_err, 
                    ymax = mean+std_err),
                width = 0.1, linewidth = 1.2) +
  scale_y_continuous(limits = c(0.7, 1)) +
  labs(y = "cv roc_auc") +
  theme_bw()

#############################################################


# 校准曲线变种
predtest3 <- predtest %>%
  group_by(model) %>%
  arrange(model, .pred_T) %>%
  mutate(.pred_No = 1 - .pred_T,
         YesCount = cumsum(y == "T"),
         YesSum = sum(y == "T"),
         YesPct = YesCount / YesSum)
predtest3
predtest3 %>%
  ggplot(aes(x = .pred_T, y = YesPct, colour = model)) +
  geom_point() +
  geom_line(aes(group = model)) +
  theme_bw()


# ROC, NRI, IDI
library(jsmodule)
library(pROC)
m1 <- glm(vs ~ am + gear, data = mtcars, family = binomial)
m2 <- glm(vs ~ am + gear + wt, data = mtcars, family = binomial)
m3 <- glm(vs ~ am + gear + wt + mpg, data = mtcars, family = binomial)
roc1 <- roc(m1$y, predict(m1, type = "response"))
plot(roc1)
roc2 <- roc(m2$y, predict(m2, type = "response"))
plot(roc2, add = T, col = "blue")
roc3 <- roc(m3$y, predict(m3, type = "response"))
plot(roc3, add = T, col = "red")

list.roc <- list(roc1, roc2, roc3)
ROC_table(list.roc)



##############################################################




