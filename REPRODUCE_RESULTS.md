
# 复现 CST-Former Large (31.3% F-score) 结果步骤指南

本文档将指导您如何使用项目中提供的预训练模型，一步步复现 `README.md` 中报告的最佳结果。

**目标**: 复现 `CST-Former Large w/ NGCC` 模型在 STARSS23 开发集上的测试结果 (F-score: 31.3%)。

---

### **第一步：修改参数文件以启用评估模式**

为了加载预训练模型并仅进行评估，我们需要对参数文件进行一次简单的修改。

1.  **打开文件**: `@/home/yjp/ngcc-seld/parameters.py`
2.  **定位到 `task_id = 333` 的参数部分**: 找到 `elif task_id == '333':` 这部分代码。
3.  **修改参数**: 在该代码块中，找到 `'mode': 'dev'` 这一行，并将其修改为 `'mode': 'eval'`。同时，我们需要明确指定要加载的预训练模型路径。

修改后的代码块应如下所示：

```python
    elif task_id == '333':
        params['model'] = 'cstformer'
        params['modality'] = 'audio'
        params['dataset'] = 'ngcc'
        params['tracks'] = 3
        params['max_tau'] = 16
        params['saved_chunks'] = True
        params['multi_accdoa'] = True
        params['use_raw'] = True
        params['f_pool_size'] = [4, 4, 2]
        params['t_pool_size'] = [4, 4, 2]
        params['nb_cnn2d_filt'] = 128
        params['rnn_size'] = 512
        params['fnn_size'] = 1024
        params['nb_epochs'] = 100
        params['patience'] = 20
        params['eval_freq'] = 5
        params['lr'] = 1e-4
        params['final_lr'] = 1e-6
        params['warmup'] = 5
        params['batch_size'] = 16
        params['relative_dist'] = False
        params['no_dist'] = True
        params['cst_type'] = 'large'
        
        # --- 以下是需要修改和确认的部分 ---
        params['mode'] = 'eval'  # 将 'dev' 修改为 'eval'
        params['pretrained_model_weights'] = 'models/333_cst-3t16c-large.h5' # 添加这一行来指定模型
```

---

### **第二步：提取测试集特征**

模型需要 `NGCC` 特征作为输入。您需要先为 `STARSS23` 数据集的测试部分提取这些特征。

*   **执行命令**:
    ```bash
    python batch_feature_extraction.py 9
    ```
*   **作用**: 此命令会读取 `data_2024` 文件夹中的原始音频，生成 `NGCC+MS` 特征，并保存在 `feat_label_dir` 文件夹中。

---

### **第三步：运行模型进行评估**

现在，所有配置都已完成。运行主脚本以启动评估。

*   **执行命令**:
    ```bash
    python3 train_seldnet.py 333 eval_run
    ```
*   **参数说明**:
    *   `333`: 我们在第一步中修改的任务ID。
    *   `eval_run`: 一个自定义的作业ID，您可以随意命名。
*   **作用**:
    1.  脚本会进入 `'eval'` 模式。
    2.  自动加载 `models/333_cst-3t16c-large.h5` 这个预训练模型。
    3.  使用第二步生成的特征作为输入，进行推理预测。
    4.  将预测结果（每个测试文件一个 `.csv`）保存在 `dcase_output` 目录下的一个新文件夹中。

---

### **第四步：计算并查看最终分数**

最后一步，使用评估脚本来计算并验证分数。

*   **找到结果路径**: 在上一步的命令行输出中，找到类似下面的一行：
    `Dumping recording-wise eval results in: dcase_output/models/333_cst-3t16c-large.h5_..._eval`
    这个路径就是您的结果文件所在的位置。

*   **执行命令**:
    ```
    python3 train_seldnet.py 666 focal_loss_strategy
    ```
    *   **[您的参考文件路径]**: 应为元数据所在路径，即 `@/home/yjp/ngcc-seld/data_2024/metadata_dev/test`。
    *   **[您的结果文件路径]**: 填入您上一步找到的结果路径。

*   **查看结果**: 运行后，您将在终端看到计算出的各项指标，包括 F-score, DOAE, 和 RDE。这里的 F-score 应该会非常接近 `31.3%`。

---

按照以上四个步骤操作，您就可以成功复现项目报告的最佳结果。
