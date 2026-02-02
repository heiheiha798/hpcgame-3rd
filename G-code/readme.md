**显存峰值不允许超过 48GB**。

我们要求使用完整的 BF16 精度的模型进行计算，不允许使用量化、剪枝等技术。

handout中有两个文件，prefill.py和interact.py。你需要修改prefill.py，我们会使用interact.py来调用你的prefill.py，通过标准输入，以json数组字符串形式传入输入文本，期望获取loss结果。

interact.py会等待prefill.py输出ready后，输入文本并开始计时，因此加载模型和预处理的时间不计入评分。

interact.py调用prefill.py的命令行参数如下：

```bash
python3 prefill.py --model_path <模型路径>
```

## 输入输出格式

### 输入和交互格式

程序可以用一定的时间进行预处理，该部分用时不影响评分。程序准备好后需要输出一行`ready`到标准输出，表示可以接受输入并开始计时。

从标准输入读取一行包含了所有输入的文本的json数组字符串。

### 输出格式

按照输入文本数组顺序，输出对应的loss值，每个loss占一行。

## 评分方法

输出的 loss 结果与参考实现的误差需要通过BFloat16精度的数值比较，要求相对误差不超过 5%，或者在数值接近0时，允许绝对误差不超过 1e-2，伪代码：

```python
def is_close(a: bfloat16, b: bfloat16) -> bool:
    if abs(b) > 1e-3:
        return abs(a - b) / abs(b) <= 0.05
    else:
        return abs(a - b) <= 1e-2
```