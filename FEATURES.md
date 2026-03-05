# 眼像特征说明

## 特征概览

本系统从10个眼部姿势图像中提取几何、纹理和跨姿势特征。

**姿势定义：**

| 姿势     | 说明   | 姿势     | 说明   |
|--------|------|--------|------|
| LDown  | 左眼向下 | RDown  | 右眼向下 |
| LLeft  | 左眼向左 | RLeft  | 右眼向左 |
| LN     | 左眼中性 | RN     | 右眼中性 |
| LRight | 左眼向右 | RRight | 右眼向右 |
| LUp    | 左眼向上 | RUp    | 右眼向上 |

**特征命名规范：**

```
{pose}_geo_{feature_name}    # 几何特征
{pose}_tex_{feature_name}    # 纹理特征
{feature_name}               # 跨姿势特征
```

## 几何特征（每姿势26个）

### 基础形态

- `area` - 区域面积
- `perimeter` - 周长
- `compactness` - 紧密度
- `circularity` - 圆形度
- `aspect_ratio` - 宽高比
- `rectangularity` - 矩形度
- `solidity` - 实心度
- `convexity` - 凸性
- `elongation` - 伸长度
- `form_factor` - 形状因子

### Hu矩

- `hu_moment_1` 至 `hu_moment_7`

### 对称性

- `sym_horizontal` - 水平对称性
- `sym_vertical` - 垂直对称性
- `centroid_offset_x` - 质心X偏移
- `centroid_offset_y` - 质心Y偏移

### 边缘

- `edge_length` - 边缘长度
- `edge_curv_mean` - 平均曲率
- `edge_curv_var` - 曲率方差
- `fractal_dim` - 分形维数
- `edge_dir_entropy` - 方向熵

## 纹理特征（每姿势69个）

### GLCM（13个）

- `glcm_contrast`
- `glcm_correlation`
- `glcm_energy`
- `glcm_homogeneity`
- `glcm_dissimilarity`
- `glcm_ASM`
- `glcm_entropy`
- `glcm_variance`
- `glcm_autocorr`
- `glcm_cluster_shade`
- `glcm_cluster_prom`
- `glcm_max_prob`
- `glcm_inv_diff_mom`

### LBP（15个）

- `lbp_mean`
- `lbp_variance`
- `lbp_skewness`
- `lbp_kurtosis`
- `lbp_mode_1` 至 `lbp_mode_10`
- `lbp_uniformity`

### Gabor（12个）

- `gabor_mean_1` 至 `gabor_mean_12`

### 小波（13个）

- `wavelet_approx_1` 至 `wavelet_approx_3`
- `wavelet_detail_H_1` 至 `wavelet_detail_H_3`
- `wavelet_detail_V_1` 至 `wavelet_detail_V_3`
- `wavelet_detail_D_1` 至 `wavelet_detail_D_3`
- `wavelet_entropy`

### 统计（4个）

- `stat_mean`
- `stat_variance`
- `stat_skewness`
- `stat_kurtosis`

### 梯度（4个）

- `gradient_mean`
- `gradient_var`
- `edge_density`
- `dir_consistency`

### 颜色（8个）

- `color_hue_entropy`
- `color_sat_entropy`
- `color_val_entropy`
- `color_red_contrast`
- `color_green_contrast`
- `color_blue_contrast`
- `color_richness`
- `color_unique_count`

## 跨姿势特征（19个）

- `inter_pose_geo_var`
- `inter_pose_tex_var`
- `left_right_geo_sym`
- `left_right_tex_sym`
- `gaze_dir_consistency`
- `pose_change_magnitude`
- `dominant_pose_feature`
- `stable_pose_feature`
- `gaze_pattern_entropy`
- `abnormal_pose_count`
- `pose_completeness`
- `effective_pose_count`
- `missing_pose_pattern`
- `gaze_horizontal_var`
- `gaze_vertical_var`
- `gaze_transition_smoothness`
- `asymmetry_index`
- `outlier_pose_ratio`
- `confidence_score`
