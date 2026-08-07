# 变量与赋值

来源: https://example.org/basics

变量是给对象起的名字。`=` 把右边的对象绑定到左边的名字。

```python
count = 3
print(count)  # 3
```

## 重新绑定

重新赋值只是让名字指向新对象：

```python
x = 1
x = "hi"
print(x)  # hi
```

---

# 函数

来源: https://example.org/functions

## 定义函数

用 `def` 定义函数，`return` 返回值：

```python
def add(a, b):
    return a + b

print(add(1, 2))  # 3
```

## 默认参数

参数可以有默认值，调用时可省略：

```python
def greet(name, greeting="你好"):
    return greeting + ", " + name

greet("小明")  # '你好, 小明'
