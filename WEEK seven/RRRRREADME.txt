第一第二问：
1、preprocess   把复杂的运输网络，降维成单位数量的铁管，从一点到到另点的最低运输费用
2、compare-all-models    解决“买钢管+运钢管+铺设碰头”的一揽子问题，通过四种方式计算：虚拟中点法、微元离散法、解析求导断点法、GEKKO 二次规划
3、solve_Q2_full_sensitivity.py  进行钢管价格和产量的敏感性测试，得出的是结果这些波动对工程总造价的影响
4、 solve_Q2_meterfactory.py  量化钢管的涨价对于运输网络的实际影响，称为物流洗牌程度。
5、solve_Q2_road_sensitivity.py  破坏具体的路段，根据造价和物流的波动对重要路段进行排名
6、 1.py  集成，结果是发货厂、目的节点、运费、单价、具体路线
7、2222.py  道路重要性的可视化
第三问：

02a_preprocess_q3.py  数据预处理
02b_main_model_q3.py  主要