import scipy.io

# 加载 .mat 文件
mat_file = scipy.io.loadmat('/mnt/cephfs/dataset/mpii/annot/gt_validation.mat')

# 查看文件中包含的所有变量名
print("文件中的变量名:")
for key in mat_file.keys():
    print(key)

# 查看特定变量的值和类型
# 假设你想查看名为 'your_variable_name' 的变量
your_variable_name = mat_file.get('your_variable_name')
if your_variable_name is not None:
    print("变量类型:", type(your_variable_name))
    print("变量值:", your_variable_name)