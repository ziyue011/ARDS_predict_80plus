# 模型机器---R语言tidymodels包机器学习分类与回归模型---二分类---xgboost

# https://www.tidymodels.org/find/parsnip/
# https://parsnip.tidymodels.org/reference/boost_tree.html
# https://parsnip.tidymodels.org/reference/details_boost_tree_xgboost.html

# 模型评估指标
# https://cran.r-project.org/web/packages/yardstick/vignettes/metric-types.html


library(tidymodels)

# 读取数据
Heart <- readr::read_csv(file.choose()) # tibble
colnames(Heart)

# 修正变量类型
# 将分类变量转换为factor
for(i in c(3,4,7,8,10,12,14,15)){
  Heart[[i]] <- factor(Heart[[i]])
}
# 变量类型修正后数据概况
skimr::skim(Heart)

###############################################################

# 数据拆分
set.seed(4321)
datasplit <- initial_split(Heart, prop = 0.75, strata = AHD)
traindata <- training(datasplit)
testdata <- testing(datasplit)

###############################################################

# 数据预处理
# 先对照训练集写配方
datarecipe <- recipe(AHD ~ ., traindata) %>%
  step_rm(Id) %>%
  step_naomit(all_predictors(), skip = F) %>%
  step_dummy(all_nominal_predictors()) %>%
  prep()
datarecipe

# 按方处理训练集和测试集
traindata2 <- bake(datarecipe, new_data = NULL) %>%
  dplyr::select(AHD, everything())
testdata2 <- bake(datarecipe, new_data = testdata) %>%
  dplyr::select(AHD, everything())

# 数据预处理后数据概况
skimr::skim(traindata2)
skimr::skim(testdata2)

###############################################################

# 训练模型
# 设定模型
model_xgboost <- boost_tree(
  mode = "classification",
  engine = "xgboost",
  mtry = tune(),
  trees = 1000,
  min_n = tune(),
  tree_depth = tune(),
  learn_rate = tune(),
  loss_reduction = tune(),
  sample_size = tune(),
  stop_iter = 25
) %>%
  set_args(validation = 0.2)
model_xgboost

# workflow
wk_xgboost <- 
  workflow() %>%
  add_model(model_xgboost) %>%
  add_formula(y ~ .)
wk_xgboost

# 重抽样设定-5折交叉验证
set.seed(112233)
folds <- vfold_cv(traindata2, v = 10)
folds

# 超参数寻优范围
hpset_xgboost <- parameters(
  mtry(range = c(2, 4)),          # 缩小范围 (原最优=2)
  min_n(range = c(5, 15)),        # 适度上移 (原最优=5)
  tree_depth(range = c(1, 6)),    # 保持扩展但监控过拟合
  learn_rate(range = c(-2.5, -1)),# 缩小范围 (原最优≈10^-2.2)
  loss_reduction(range = c(-2, 0)),# 上移范围 (原最优≈10^-1.46)
  sample_prop(range = c(0.85, 1))
)
# hpgrid_xgboost <- 
#   grid_regular(hpset_xgboost, levels = c(3, 2, 2, 3, 2, 2))
set.seed(42)
hpgrid_xgboost <- grid_random(hpset_xgboost, size = 5)
hpgrid_xgboost


# 交叉验证随机搜索过程
set.seed(42)
tune_xgboost <- wk_xgboost %>%
  tune_grid(resamples = folds,
            grid = hpgrid_xgboost,
            metrics = metric_set(yardstick::accuracy, 
                                 yardstick::roc_auc, 
                                 yardstick::pr_auc),
            control = control_grid(save_pred = T, verbose = T))

# 图示交叉验证结果
autoplot(tune_xgboost)
eval_tune_xgboost <- tune_xgboost %>%
  collect_metrics()
eval_tune_xgboost

# 经过交叉验证得到的最优超参数
hpbest_xgboost <- tune_xgboost %>%
  select_best(metric = "roc_auc")
hpbest_xgboost

# 采用最优超参数组合训练最终模型
set.seed(42)
final_xgboost <- wk_xgboost %>%
  finalize_workflow(hpbest_xgboost) %>%
  fit(traindata2)
final_xgboost

# 提取最终的算法模型
final_xgboost2 <- final_xgboost %>%
  extract_fit_engine()

# 变量重要性
importance_matrix <- xgb.importance(model = final_xgboost2)
print(importance_matrix)
xgb.plot.importance(importance_matrix = importance_matrix,
                    measure = "Cover",
                    col = "skyblue")
# SHAP
colnames(traindata2)
xgb.plot.shap(data = as.matrix(traindata2[,-1]), 
              model = final_xgboost2,
              top_n = 5)



###############################################################

# 应用模型-预测训练集
predtrain_xgboost <- final_xgboost %>%
  predict(new_data = traindata2, type = "prob") %>%
  bind_cols(traindata2 %>% select(y)) %>%
  mutate(dataset = "train")
predtrain_xgboost 
# 评估模型ROC曲线-训练集上
levels(traindata2$y)
roctrain_xgboost <- predtrain_xgboost %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  mutate(dataset = "train")
roctrain_xgboost
autoplot(roctrain_xgboost)

# 约登法则对应的p值
yueden_xgboost <- roctrain_xgboost %>%
  mutate(yueden = sensitivity + specificity - 1) %>%
  slice_max(yueden) %>%
  pull(.threshold)
yueden_xgboost
# 预测概率+约登法则=预测分类
predtrain_xgboost2 <- predtrain_xgboost %>%
  mutate(.pred_class = 
           factor(ifelse(.pred_1 >= yueden_xgboost, "1", "0")))
predtrain_xgboost2
# 混淆矩阵
cmtrain_xgboost <- predtrain_xgboost2 %>%
  conf_mat(truth = y, estimate = .pred_class)
cmtrain_xgboost
autoplot(cmtrain_xgboost, type = "heatmap") +
  scale_fill_gradient(low = "white", high = "skyblue") +
  theme(text = element_text(size = 15))

# 合并指标
eval_train_xgboost <- cmtrain_xgboost %>%
  summary(event_level = "second") %>%
  bind_rows(predtrain_xgboost %>%
              roc_auc(y, .pred_1, event_level = "second")) %>%
  mutate(dataset = "train")
eval_train_xgboost

###############################################################

# 应用模型-预测测试集
predtest_xgboost <- final_xgboost %>%
  predict(new_data = testdata2, type = "prob") %>%
  bind_cols(testdata2 %>% select(y)) %>%
  mutate(dataset = "test") %>%
  mutate(model = "xgboost")
predtest_xgboost

# 评估模型ROC曲线-测试集上
roctest_xgboost <- predtest_xgboost %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  mutate(dataset = "test")
roctest_xgboost
autoplot(roctest_xgboost)


# 预测概率+约登法则=预测分类
predtest_xgboost2 <- predtest_xgboost %>%
  mutate(.pred_class = 
           factor(ifelse(.pred_1 >= 0.5, "1", "0")))
predtest_xgboost2
# 混淆矩阵
cmtest_xgboost <- predtest_xgboost2 %>%
  conf_mat(truth = y, estimate = .pred_class)
cmtest_xgboost
autoplot(cmtest_xgboost, type = "heatmap") +
  scale_fill_gradient(low = "white", high = "skyblue") +
  theme(text = element_text(size = 15))
# 合并指标
eval_test_xgboost <- cmtest_xgboost %>%
  summary(event_level = "second") %>%
  bind_rows(predtest_xgboost %>%
              roc_auc(y, .pred_1, event_level = "second")) %>%
  mutate(dataset = "test")
eval_test_xgboost

###############################################################


# 合并训练集和测试集上ROC曲线
roctrain_xgboost %>%
  bind_rows(roctest_xgboost) %>%
  mutate(dataset = factor(dataset, levels = c("train", "test"))) %>%
  ggplot(aes(x = 1-specificity, y = sensitivity, color = dataset)) +
  geom_path(linewidth = 1) +
  theme_bw()

# 合并训练集和测试集上性能指标
eval_xgboost <- eval_train_xgboost %>%
  bind_rows(eval_test_xgboost) %>%
  mutate(model = "xgboost")
eval_xgboost
print(eval_xgboost, n = 30)
#############################################################

# 最优超参数的交叉验证指标平均结果
eval_best_cv_xgboost <- eval_tune_xgboost %>%
  inner_join(hpbest_xgboost[, 1:6])
eval_best_cv_xgboost

# 最优超参数的交叉验证指标具体结果
eval_best_cv5_xgboost <- tune_xgboost %>%
  collect_predictions() %>%
  inner_join(hpbest_xgboost[, 1:6]) %>%
  group_by(id) %>%
  roc_auc(y, .pred_1) %>%
  ungroup() %>%
  mutate(model = "xgboost") %>%
  inner_join(eval_best_cv_xgboost[c(7,9,11)])
eval_best_cv5_xgboost

# 保存评估结果
save(final_xgboost,
     predtest_xgboost,
     eval_xgboost,
     eval_best_cv5_xgboost, 
     file = "E:/桌面/学习/mimic数据库学习/20251016ARDS确诊后三种模型/中青年/model/evalresult_xgboost.RData")

# 最优超参数的交叉验证指标图示
eval_best_cv5_xgboost %>%
  filter(.metric == "roc_auc") %>%
  ggplot(aes(x = id, y = .estimate, group = 1)) +
  geom_point() +
  geom_line() +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "", y = "roc_auc") +
  theme_bw()

# 最优超参数的交叉验证图示
tune_xgboost %>%
  collect_predictions() %>%
  inner_join(hpbest_xgboost[, 1:6]) %>%
  group_by(id) %>%
  roc_curve(y, .pred_1, event_level = "second") %>%
  ungroup() %>%
  ggplot(aes(x = 1-specificity, y = sensitivity, color = id)) +
  geom_path(linewidth = 1) +
  theme_bw()


###################################################################

# 自变量数据集
colnames(traindata2)
traindatax <- traindata2[,-1]
colnames(traindatax)

# iml包
library(iml)
predictor_model <- Predictor$new(
  final_xgboost, 
  data = traindatax,
  y = traindata2$y,
  predict.function = function(model, newdata){
    predict(model, newdata, type = "prob") %>%
      pull(2)
  }
)

# 变量重要性-基于置换
imp_model <- FeatureImp$new(
  predictor_model, 
  loss = function(actual, predicted){
    return(1-Metrics::auc(as.numeric(actual=="1"), predicted))
  }
)
# 数值
imp_model$results
# 图示
imp_model$plot() +
  theme_bw()


# 变量效应
pdp_model <- FeatureEffect$new(
  predictor_model, 
  feature = "Age",
  method = "pdp"
)
# 数值
pdp_model$results
# 图示
pdp_model$plot() +
  theme_bw()

# 所有变量的效应全部输出
effs_model <- FeatureEffects$new(predictor_model, method = "pdp")
# 数值
effs_model$results
# 图示
effs_model$plot()

# 单样本shap分析
shap_model <- Shapley$new(
  predictor_model, 
  x.interest = traindatax[1,]
)
# 数值
shap_model$results
# 图示
shap_model$plot() +
  theme_bw()

# 基于所有样本的shap分析
# fastshap包
library(fastshap)
library(shapviz)
shap <- explain(
  final_xgboost, 
  X = as.data.frame(traindatax),
  nsim = 10,
  adjust = T,
  pred_wrapper = function(model, newdata) {
    predict(model, newdata, type = "prob") %>% pull(2)
  }
)

# 单样本图示
sv_force(object = shap[1L, ], 
           feature_values = as.data.frame(traindatax)[1L, ], 
           baseline = mean(predtrain_xgboost$.pred_1), 
           display = "viewer") 

# 变量重要性
autoplot(shap, fill = "skyblue") +
  theme_bw()

# 步骤1：创建特征名称映射（示例，替换为你的实际映射）
feature_name_mapping <- c(
  "Omin" = "PaO2/FiO2","norepinephrine_X1"="Norepinephrine","vasopressin_X1"="Vasopressin","cerebrovascular_disease_X1"="Cerebrovascular Disease",
  "hyperlipidmia_X1"="Hyperlipidmia","bunbaseICU"="Bun","aniongapbaseICU"="Anion Gap","weight"="Weight","age"="Age",
  "MgionicICUbase"="Mg","PTbaseICU"="PT","heart_rate"="Heart Rate","temperature"="Temprerature","resp_rate"="Respiratory Rate",
  "alpbaseICU"="ALP","ethnicity_X3"="Ethnicity Other","HTN_total_X1"="HTN","metastatic_solid_tumor_X1"="Metastatic Solid Tumor",
  "epinephrine_X1"="Epinephrine","paraplegia_X1"="Paraplegia","WBCicubase"="WBC","mild_liver_disease_X1"="Mild Liver Disease",
  "peripheral_vascular_disease_X1"="Peripheral Vascular Disease","dopamine_X1"="Dopamine","dobutamine_X1"="Dobutamine",
  "ethnicity_X2"="Ethnicity Black"
)
variable_to_hide <- c("HTN_total_X2") 
# 步骤2：在数据处理流程中应用名称映射
data1 <- shap %>%
  as.data.frame() %>%
  dplyr::mutate(id = 1:n()) %>%
  pivot_longer(cols = -(ncol(traindatax)+1), values_to = "shap") %>%
  # 应用名称映射
  dplyr::mutate(name = dplyr::recode(name, !!!feature_name_mapping))

shapimp <- data1 %>%
  dplyr::group_by(name) %>%
  dplyr::summarise(shap.abs.mean = mean(abs(shap))) %>%
  dplyr::arrange(shap.abs.mean) %>%
  dplyr::mutate(name = forcats::as_factor(name))

data2 <- traindatax  %>%
  dplyr::mutate(id = 1:n()) %>%
  pivot_longer(cols = -(ncol(traindatax)+1)) %>%
  # 应用相同的名称映射
  dplyr::mutate(name = dplyr::recode(name, !!!feature_name_mapping))

# 步骤3：在绘图代码中使用新名称
library(ggbeeswarm)
data1 %>%
  left_join(data2) %>%
  dplyr::rename("feature" = "name") %>%
  dplyr::filter(feature != variable_to_hide) %>%
  dplyr::group_by(feature) %>%
  dplyr::mutate(
    value = (value - min(value)) / (max(value) - min(value)),
    feature = factor(feature, levels = levels(shapimp$name)[levels(shapimp$name) != variable_to_hide])
  ) %>%
  dplyr::ungroup() %>%
  ggplot(aes(x = shap, y = feature, color = value)) +
  geom_quasirandom(width = 0.2) +
  scale_color_gradient(
    low = "red", 
    high = "blue", 
    breaks = c(0, 1), 
    labels = c(" Low", "High "), 
    guide = guide_colorbar(
      barwidth = 1, 
      barheight = 20,
      ticks = FALSE,
      title.position = "right",
      title.hjust = 0.5
    )
  ) +
  labs(
    x = "SHAP value", 
    y = "Feature",
    color = "Feature value"
  ) +
  theme_bw() +
  theme(
    # 增大并加粗y轴标签（特征名称）
    axis.text.y = element_text(size = 15, face = "bold"),
    
    # 增大并加粗坐标轴标题
    axis.title.x = element_text(size = 16, face = "bold"),     # SHAP value标题
    axis.title.y = element_text(size = 16, face = "bold"),     # Feature标题
    
    # 增大并加粗图例标题
    legend.title = element_text(size = 16, face = "bold", angle = -90, vjust = 0.5),
    
    # (可选) 如果需要也增大图例标签
    legend.text = element_text(size = 12),
    
    # (可选) 增大y轴刻度间距（使特征标签不拥挤）
    axis.ticks.length.y = unit(0.3, "cm")
  )
# 单变量shap图示
data1 %>%
  left_join(data2) %>%
  dplyr::rename("feature" = "name") %>%
  dplyr::filter(feature == "aniongap") %>%
  ggplot(aes(x = value, y = shap)) +
  geom_point() +
  geom_smooth(se = F, span = 0.5) +
  labs(x = "aniongap") +
  theme_bw()
###########################################################
###DCA曲线
library(tidymodels)
library(dplyr)
library(dcurves)
library(ggplot2)
library(gtsummary)
# 转换为数据框（dcurves包需要）
df <- data.frame(
  XGBoost = predtest_xgboost2$.pred_1,
  true_label = factor(predtest_xgboost2$y, levels = c(0,1)) # 转为因子
)
dca_plot <- df %>%
  dca(true_label ~ XGBoost, data = .) %>%
  plot(smooth = TRUE,   # 平滑曲线（推荐）
       show_ggplot_code = FALSE) # 隐藏ggplot代码

# 显示图形
print(dca_plot)
############################################################
####SHAP
readRDS("xgb_model.rds")->final_xgboost2
# 安装并加载shapviz包
if (!require("shapviz")) install.packages("shapviz")
library(shapviz)
library(ggplot2)
library(xgboost)

# 1. 获取模型的特征名
model_feature_names <- final_xgboost2$feature_names

# 2. 准备特征矩阵 - 确保使用与模型相同的特征名
features_original <- as.matrix(traindata2[, -1])

colnames(features_original) <- model_feature_names

# 3. 定义变量名映射（使用模型的特征名）
var_names <- c(
  "Omin" = "PaO2/FiO2","norepinephrine_X1"="Norepinephrine","vasopressin_X1"="Vasopressin","cerebrovascular_disease_X1"="Cerebrovascular Disease",
  "hyperlipidmia_X1"="Hyperlipidmia","bunbaseICU"="Bun","aniongapbaseICU"="Anion Gap","weight"="Weight","age"="Age",
  "MgionicICUbase"="Mg","PTbaseICU"="PT","heart_rate"="Heart Rate","temperature"="Temprerature","resp_rate"="Respiratory Rate",
  "alpbaseICU"="ALP","ethnicity_X3"="Ethnicity Other","HTN_total_X1"="HTN","metastatic_solid_tumor_X1"="Metastatic Solid Tumor",
  "epinephrine_X1"="Epinephrine","paraplegia_X1"="Paraplegia","WBCicubase"="WBC","mild_liver_disease_X1"="Mild Liver Disease",
  "peripheral_vascular_disease_X1"="Peripheral Vascular Disease","dopamine_X1"="Dopamine","dobutamine_X1"="Dobutamine",
  "ethnicity_X2"="Ethnicity Black"
  # 添加您需要的其他变量映射
)

# 4. 计算SHAP值 - 使用与模型匹配的特征名
shap_xgboost <- shapviz(final_xgboost2, X_pred = features_original)

# 5. 应用新的变量名到SHAP对象
colnames(shap_xgboost$S) <- ifelse(
  colnames(shap_xgboost$S) %in% names(var_names),
  var_names[colnames(shap_xgboost$S)],
  colnames(shap_xgboost$S)
)

colnames(shap_xgboost$X) <- ifelse(
  colnames(shap_xgboost$X) %in% names(var_names),
  var_names[colnames(shap_xgboost$X)],
  colnames(shap_xgboost$X)
)

# 6. 自定义主题和颜色方案
my_theme <- function() {
  theme_bw(base_size = 12) +
    theme(
      plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
      axis.title = element_text(size = 12, face = "bold"),
      axis.text = element_text(size = 10),
      legend.title = element_text(size = 10, face = "bold"),
      legend.text = element_text(size = 9),
      panel.grid.major = element_line(color = "grey90", size = 0.2),
      panel.grid.minor = element_blank()
    )
}

# 自定义颜色方案
positive_color <- "#FF6B6B"  # 红色
negative_color <- "#4ECDC4"  # 蓝绿色
feature_color <- "#1A535C"   # 深蓝绿色

# 7. 绘制单个样本瀑布图（强制使用自定义颜色）
waterfall_plot <- sv_waterfall(shap_xgboost, row_id = 2,max_display = Inf) +
  ggtitle("Individual Prediction Explanation - Waterfall Plot") +
  scale_fill_manual(
    values = c(positive_color, negative_color),
    labels = c("Increases Risk", "Decreases Risk")
  ) +
  labs(x = "Feature", y = "Contribution to SHAP Value") +
  my_theme()

# 强制覆盖默认颜色
waterfall_plot$layers[[1]]$aes_params$fill <- waterfall_plot$layers[[1]]$aes_params$fill
###过滤
waterfall_plot_filtered <- waterfall_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
print(waterfall_plot_filtered)

# 8. 单个样本力图（强制使用自定义颜色）
# 正确的sv_force调用方式 - 使用有效的参数
force_plot <- sv_force(
  object = shap_xgboost,
  row_id = 3,
  max_display = Inf,
  fill_colors = c(positive_color, negative_color),  # 红色和绿色
  # format_fun = function(z) prettyNum(z, digits = 3, scientific = FALSE), # 移除无效参数
  bar_label = "Increases Risk",  # 正SHAP值标签
  bar_label_ns = "Decreases Risk",  # 负SHAP值标签
  bar_label_size = 3.2,
  show_annotation = TRUE,
  annotation_size = 3.2
) +
  ggtitle("Individual Prediction Explanation - Force Plot") +
  my_theme()
force_plot_filtered <- force_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
# 显示图形
print(force_plot_filtered)

# 9. 变量重要性蜂群图（美化版）
beeswarm_plot <- sv_importance(shap_xgboost, kind = "beeswarm",max_display = Inf) +
  ggtitle("Feature Importance Distribution") +
  scale_color_gradientn(
    colours = c(negative_color, feature_color, positive_color),
    guide = guide_colorbar(title = "Feature Value")
  ) +
  labs(x = "Mean |SHAP Value|", y = "Feature") +
  my_theme()

print(beeswarm_plot)
##隐藏种族
beeswarm_plot_filtered <- beeswarm_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )

print(beeswarm_plot_filtered)
# 10. 变量重要性柱状图（美化版）
bar_plot <- sv_importance(shap_xgboost,max_display = Inf) +
  ggtitle("Feature Importance Ranking") +
  geom_col(fill = feature_color, alpha = 0.8) +
  labs(x = "Mean |SHAP Value|", y = "Feature") +
  my_theme()
bar_plot_filtered <- bar_plot +
  scale_y_discrete(
    limits = function(levels) levels[levels != "HTN_total_X2"]
  )
print(bar_plot_filtered)
###########移除种族
bar_plot + 
  scale_y_discrete(limits = function(x) x[x != "Ethnicity Other"])
# 11. 单个变量依赖图（美化版）
dependence_plot <- sv_dependence(shap_xgboost, "Age", alpha = 0.7, size = 2, color_var = NULL) +
  ggtitle("Effect of Age on Prediction") +
  geom_point(color = positive_color, alpha = 0.6) +
  geom_smooth(color = feature_color, size = 1.2, se = FALSE, method = "loess") +
  labs(x = "Age", y = "SHAP Value") +
  my_theme()

print(dependence_plot)

# 12. 多个变量偏相关依赖图（美化版）
multi_dependence_plot <- sv_dependence(shap_xgboost, v = c("Age"), alpha = 0.7, size = 1.5) +
  ggtitle("Feature Dependencies") +
  geom_point(aes(color = value), alpha = 0.6) +
  geom_smooth(aes(group = 1), color = feature_color, size = 1.2, se = FALSE) +
  scale_color_gradientn(
    colours = c(negative_color, feature_color, positive_color),
    guide = guide_colorbar(title = "Feature Value")
  ) +
  labs(x = "Feature Value", y = "SHAP Value") +
  facet_wrap(~ variable, scales = "free_x") +
  my_theme()

print(multi_dependence_plot)

# 13. 保存所有图形
ggsave("shap_waterfall.png", waterfall_plot, width = 10, height = 6, dpi = 300)
ggsave("shap_force.png", force_plot, width = 10, height = 6, dpi = 300)
ggsave("shap_beeswarm.png", beeswarm_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_importance.png", bar_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_dependence.png", dependence_plot, width = 9, height = 7, dpi = 300)
ggsave("shap_multi_dependence.png", multi_dependence_plot, width = 10, height = 8, dpi = 300)

####################################
########校准曲线
# 加载必要的包
library(ggplot2)
library(dplyr)

# 假设你的预测结果存储在名为predtestdata的列表中
# 创建模拟数据示例（实际使用时替换为你的数据）
set.seed(123)
predtestdata <- list(
  .pred1 = runif(1000, min = 0, max = 1),  # 预测概率
  pred_class = rbinom(1000, 1, 0.6),        # 预测类别
  y = rbinom(1000, 1, 0.5)                 # 实际结果
)

# 转换为数据框
df <- data.frame(
  pred_prob = predtest_xgboost2$.pred_1,
  actual = as.numeric(as.character(predtest_xgboost2$y))  # 确保实际结果是数值型
)

# 创建分箱（将预测概率分成10个等宽区间）
df <- df %>%
  mutate(pred_bin = cut(pred_prob, 
                        breaks = seq(0, 1, by = 0.1), 
                        include.lowest = TRUE))

# 计算每个分箱的校准统计量
calibration_df <- df %>%
  group_by(pred_bin) %>%
  summarise(
    mean_pred = mean(pred_prob),           # 分箱内平均预测概率
    mean_actual = mean(actual),             # 分箱内实际事件发生率
    n = n(),                               # 分箱内的样本数
    se = sqrt(mean_actual * (1 - mean_actual) / n),  # 标准误
    lower = pmax(mean_actual - 1.96 * se, 0),  # 95%置信区间下界
    upper = pmin(mean_actual + 1.96 * se, 1)   # 95%置信区间上界
  ) %>%
  na.omit()

# 绘制校准曲线
ggplot(calibration_df, aes(x = mean_pred, y = mean_actual)) +
  # 添加理想校准线（对角线）
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "gray50") +
  
  # 绘制点图（点大小反映样本量）
  geom_point(aes(size = n), color = "dodgerblue4", alpha = 0.8) +
  
  # 添加误差线（95%置信区间）
  geom_errorbar(aes(ymin = lower, ymax = upper), width = 0.02, color = "dodgerblue3") +
  
  # 添加连接线
  geom_line(color = "dodgerblue2", linewidth = 0.8) +
  
  # 调整点的大小范围
  scale_size_continuous(range = c(2, 8)) +
  
  # 设置坐标轴范围
  xlim(0, 1) + ylim(0, 1) +
  
  # 添加标题和标签
  labs(
    title = "Model Calibration Curve",  # 模型校准曲线
    subtitle = "Predicted Probability vs. Observed Event Rate",  # 预测概率 vs 实际事件发生率
    x = "Predicted Probability (Binned Average)",  # 预测概率（分箱平均值）
    y = "Observed Event Rate",  # 实际事件发生率
    size = "Sample Size"  # 样本量
  ) +
  
  # 美化主题
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5, color = "gray40"),
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )
