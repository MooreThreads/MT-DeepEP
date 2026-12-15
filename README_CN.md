# DeepEP v2

## 依赖
### 硬件：
- 8卡 S5000 服务器
### 软件需要 musa sdk 5.3.0 及以上的软件栈
- ddk: musa_5.3.0-server_amd64.deb
- mt_peermem: mt-peermem_1.5_amd64.deb
- musa_toolkits: musa_toolkits_5.3.0.tar.gz
- mccl: mccl.2.5.0.PH1.tar.gz
- mudnn: mudnn.3.5.0.PH1.tar.gz
- mtshmem: mtshmem.PH1.tar.gz
- mtml: mtml_2.5.0_amd64.deb
- torch_musa: v2.9.1

## host驱动配置
```shell
# 安装驱动
sudo dpkg -i musa_5.3.0-server_amd64.deb

# 添加驱动加载参数
sudo vim /etc/modprobe.d/mtgpu.conf
# 最后一行添加 options mtgpu tp_pci_ob_enable=1 tp_pci_vender_id=0x15B3

# 更新开机加载参数并重启服务器。
## ubuntu 系统：
sudo update-initramfs -u -k $(uname -r)
## Alinux 系统：
sudo dracut --kver $(uname -r) -f
# 然后重启服务器，下次进入系统时生效。

# 确认加载参数加载成功
cat /sys/module/mtgpu/parameters/tp_pci_vender_id
# 输出结果为 5555 即加载成功

# 安装 mt-peermem 并加载
sudo dpkg -i mt-peermem_1.5_amd64.deb
sudo modprobe -v mt_peermem
```

## 容器环境
容器环境中安装 musa sdk 软件栈
```shell
# 解压软件包
tar zxf musa_toolkits*.tar.gz
tar zxf mccl*.tar.gz
tar zxf mudnn*.tar.gz
tar zxf mtshmem*.tar.gz
tar zxf torch_musa*.tar.gz

# 安装软件包
cd ./ && dpkg -i *mtml_*.deb && cd -
cd ./musa_toolkits_install && ./install.sh && cd -
cd ./mccl && ./install.sh && cd -
cd ./mudnn && ./install_mudnn.sh && cd -
cd ./mtshmem && bash install.sh && cd -
cd ./ && pip install --force-reinstall --no-deps torch-*-cp310-cp310-linux_x86_64.whl && cd -
cd ./ && pip install --force-reinstall --no-deps torch_musa-*-cp310-cp310-linux_x86_64.whl && cd -
```

## 编译安装
```shell
# 编译
bash ./install.sh
# 安装
pip install --force-reinstall dist/*.whl
```
## 使用
使用方式对齐官方，用例参考[测试用例](tests)，安装完 DeepEP 后可以使用测试用例进行测试，看是否正常运行。此版本是 DeepEP v2 版本的适配。兼容 v1 版本的 API，测试放在 tests/legacy 的目录下。
```shell
# 单节点测试
python tests/legacy/test_intranode.py
# 单节点低延迟, MTLink 测试
python tests/legacy/test_low_latency.py
# 单节点低延迟, rdma 测试
python tests/legacy/test_low_latency.py --disable-nvlink
```
新增的 elastic API 的使用，见 tests/elastic 目录。
```shell
# 单节点 ep 测试
python tests/elastic/test_ep.py
# 单节点 pp 测试
python tests/elastic/test_pp.py
# 单节点 engram 测试
python tests/elastic/test_engram.py
# 单节点 all-gather 测试
python tests/elastic/test_agrs.py
```


## 运行前环境变量（仅适用于 legacy/v1）
对于 v1 版本的 API，以下环境变量在不同参数下有不同的性能表现，可根据实际情况做调整。
```shell
# 某些驱动版本要求设置页表大小
export MUSA_DEVICE_PAGE_SIZE=0x1000
```

```shell
# 使用 cpu nic
export NVSHMEM_IBGDA_NIC_HANDLER=cpu
# 或者使用 gpu nic
export NVSHMEM_IBGDA_NIC_HANDLER=gpu
```

```shell
# 使用 hostmem
export NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=hostmem
# 或者使用 gpumem
export NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE=gpumem
```

## FAQ
- 若使用 musa sdk 5.3.0 之前的软件栈，由于编译器 rdc 编译使用方式不同，以及对 mtx 和部分 built-in 支持不全，此版本会出现编译问题。
- 若要使用 NVSHMEM_IBGDA_NIC_HANDLER=cpu，还需要安装 mtgdrcpy