import math
import numpy as np
import torch
import pandas as pd
from pandas import DataFrame
import matplotlib.pyplot as plt
from matplotlib.pyplot import MultipleLocator
from scipy.ndimage import gaussian_filter1d
def get_related_num(response, dis):
    x = np.load(response)
    y = np.load(dis)
    #计算相关系数的代码如下
    x = x.reshape(-1)
    x = x.tolist()
    y = y.tolist()
    data = DataFrame({'x':y, 'y':x})
    r = data.corr(method='spearman')
    print(r)
def get_bar_graph(response, dis):
    
    x = np.load(response)
    y = np.load(dis)
    x = x.reshape(-1)
    print(x.shape)
    print(y.shape)
    pccs = np.corrcoef(x,y)
    print(pccs)
    X = [ [] for i in range(11)]
    cnt = np.zeros((11))
    for i in range(len(x)):
        if x[i] < 1.0:
            x[i] = math.floor(x[i]*10)
        else:
            x[i] = int(10)
        if y[i] == -1:
            continue
        X[int(x[i])].append(y[i])
        cnt[int(x[i])] += 1

    avg = [0 for i in range(11)]
    std = [0 for i in range(11)]
    #求均值
    for i in range(11):
        if cnt[i] > 0:
            temp = np.array(X[i])
            avg[i] = temp.sum()/cnt[i]
            std[i] = temp.std()/2
       
    x_label = ['[0.0,0.1)','[0.1,0.2)','[0.2,0.3)','[0.3,0.4)','[0.4,0.5)','[0.5,0.6)','[0.6,0.7)','[0.7,0.8)','[0.8,0.9)','[0.9,1.0)','[1.0,1.5)']
    # error_params=dict(elinewidth=1,ecolor='black',capsize=3)#设置误差标记参数
    # #绘制柱状图，设置误差标记以及柱状图标签
    # plt.xlabel('only gaussian response got by math.floor(min(1,max_response)*10)/10')
    # plt.ylabel('Pixel distance between target and predicted key points')
    # plt.bar(x_label, cnt, yerr=std, error_kw=error_params, tick_label=label)
    # plt.rc('font',family="Times New Roman")
    # plt.gcf().subplots_adjust(bottom=0.5)
    fig = plt.figure(figsize=(10,5))
    ax1 = fig.add_subplot(111)
    plt.xticks(fontsize=16, rotation=20, family="Times New Roman") #
    plt.yticks(fontsize=20, family="Times New Roman")
    
    temp = ax1.bar(x_label, cnt, width=0.6)
    ax1.set_ylabel('Number of samples', fontsize=20, family="Times New Roman")
    ax1.set_xlabel('Heatmap response range', fontsize=20, family="Times New Roman")
    fig.subplots_adjust(top=0.9, bottom=0.2, left=0.15, right=0.9)
    ax2 = ax1.twinx()
    ax1.xaxis.set_label_coords(0.5, -0.2)
    plt.yticks(fontsize=20, family="Times New Roman")
    
    ax2.plot(x_label, avg, 'ro-', markerfacecolor='none')
   
    # ax2.set_ylabel('Average distance between keypoints in reality and predicted', fontsize=13)
    ax2.set_ylabel('L2 distance', fontsize=20, family="Times New Roman")
    legend_font = {"family" : "Times New Roman", "size":20}
    ax2.legend(['Mean L2 distance'], loc=2, bbox_to_anchor=(0.1,1.0), prop=legend_font)
    # plt.scatter(x_label, avg, marker='o',color='r')
    cnt=0
    for a,b in zip(x_label,avg):
        if cnt==0:
            ax2.text(a, b-1.0, '%.2f' % b, ha='center', va= 'bottom',fontsize=14, family="Times New Roman")
            cnt=-1
        else:
            ax2.text(a, b+1.1, '%.2f' % b, ha='center', va= 'bottom',fontsize=14, family="Times New Roman")
    for rect in temp:
        if int(rect.get_height())==22795:
            ax1.text(rect.get_x(), rect.get_height()-300, int(rect.get_height()), ha='left', va='bottom', fontsize=14, family="Times New Roman")
        else:
            ax1.text(rect.get_x(), rect.get_height(), int(rect.get_height()), ha='left', va='bottom', fontsize=14, family="Times New Roman")
    # plt.legend('Mean L2 distance')

    plt.savefig('author_model.png')
    plt.savefig("author_model.svg", format="svg")
get_bar_graph('./MaxResponseAndDis/max_res_last.npy','./MaxResponseAndDis/dis_last.npy')
get_related_num('./MaxResponseAndDis/max_res_last.npy','./MaxResponseAndDis/dis_last.npy')
