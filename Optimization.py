import subprocess
import os
import time
import pandas as pd
import glob
from typing import Dict, List, Union, Tuple, Optional
import re
import shutil
#批量梯度下降 (Batch Gradient Descent - BGD),向前差分
class OptimizationSimulation:
    def __init__(self, sim_executable: str, input_file: str, results_dir: str, 
                 columns_name: List[str], standard_values: Dict[str, float], 
                 weights: Dict[str, float], max_iter: int = 100, 
                 perturbation: Union[float, Dict[str, float]] = 0.01, threshold: float = 0.001, 
                 learning_rate: float = 0.05):
        # 路径和文件配置
        self.sim_executable = sim_executable
        self.original_input_file = input_file
        self.results_dir = results_dir
        self.temp_input_file = os.path.join(results_dir, "optimized_input.xml")
        
        # 参数配置
        self.columns_name = columns_name
        self.standard_values = standard_values
        self.weights = weights
        
        # 优化参数
        self.max_iter = max_iter
        self.perturbation = perturbation
        self.threshold = threshold
        self.learning_rate = learning_rate
        
        # 状态变量
        self.current_error = float('inf') #在Python中，这是一个特殊的浮点数值，表示数学上的正无穷大 初始化为无穷大确保第一次迭代时，任何实际计算出的误差都会小于当前误差，使算法能正常启动
        self.current_keyvalues: List[float] = []
        self.parameters: List[Dict] = []
        self.param_perturbations: List[float] = []  # 初始化参数扰动值列表
        
        # 初始化参数
        self._parse_input_file()
    
    def run_simulation(self, input_file: Optional[str] = None, output_dir: Optional[str] = None) -> bool:
        """运行仿真程序"""
        input_file = input_file or self.temp_input_file
        
        # 构建命令
        command = [self.sim_executable, "-i", input_file]
        
        start_time = time.time()
        
        try:
            subprocess.run(
                command,
                #stdout=out,
                #stderr=err,
                text=True,
                check=True
            )
            
            # 计算运行时间
            run_time = time.time() - start_time
            
            return True
        
        except subprocess.CalledProcessError as e:
            # 计算运行时间
            run_time = time.time() - start_time
            
            print(f"\n仿真失败! 返回码: {e.returncode}")
            print(f"运行时间: {run_time:.2f} 秒")
            
            return False
        except Exception as e:
            print(f"\n发生意外错误: {str(e)}")
            return False
    
    def _find_latest_csv(self, directory: str, pattern: str = "*.csv") -> Optional[str]:
        """在指定目录中查找最新的CSV文件"""
        try:
            # 获取所有匹配的CSV文件
            csv_files = glob.glob(os.path.join(directory, pattern))
            
            if not csv_files:
                print(f"在 '{directory}' 中找不到CSV文件")
                return None
            
            # 按修改时间排序，获取最新的文件
            latest_csv = max(csv_files, key=os.path.getmtime)
            
            return latest_csv
            
        except Exception as e:
            print(f"查找最新CSV文件时出错: {str(e)}")
            return None
    
    def _extract_multiple_columns_last_values(
            self, 
            csv_path: str, 
            output_file: Optional[str] = None
        ) -> Dict[str, Union[float, int]]:
        """从CSV文件中提取指定列的最后一个值"""
        try:
            # 读取CSV文件
            df = pd.read_csv(csv_path)

            # 创建结果字典
            results = {}

            # 提取每个列的最后一个值
            for col in self.columns_name:
                if col in df.columns:
                    # 获取最后一个非空值
                    non_empty = df[col].dropna()
                    if not non_empty.empty:
                        last_value = non_empty.iloc[-1]
                        results[col] = last_value
                        #print(f"列 '{col}': 最后一个值 = {last_value} ({type(last_value).__name__})")
                    else:
                        results[col] = None
                        print(f"警告: 列 '{col}' 所有值都为空")
                else:
                    results[col] = None
                    print(f"错误: 列 '{col}' 不存在于文件中")
            
            # 保存结果到文件
            if output_file:
                with open(output_file, "w") as f:
                    f.write("列名 : 最后值\n")
                    for col, value in results.items():
                        f.write(f"{col} : {value}\n")
                print(f"\n结果已保存到: {output_file}")
            
            return results

        except Exception as e:
            print(f"处理文件时出错: {str(e)}")
            return {col: None for col in self.columns_name}
    
    def _calculate_total_simulation_error(
        self,
        actual_values: Dict[str, Union[float, int]],
        output_file: Optional[str] = None
    ) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        """计算仿真总误差"""
        absolute_errors = {}
        weighted_errors = {}

        total_error = 0.0
        for col, actual in actual_values.items():
            # 获取标准值和权重（如果缺失则使用默认值）
            standard = self.standard_values.get(col, 0.0)
            weight = self.weights.get(col, 1.0)  # 默认权重为1.0
            
            # 计算绝对误差
            abs_error = abs(actual - standard)
            absolute_errors[col] = abs_error
            
            # 计算加权误差
            weighted_error = abs_error * weight
            weighted_errors[col] = weighted_error
            
            # 累加到总误差
            total_error += weighted_error

        # 输出结果
        print("\n误差分析结果:")
        print(f"{'列名':<15} {'实际值':>10} {'标准值':>10} {'绝对误差':>12} {'权重':>8} {'加权误差':>12}")
        print("-" * 90)
        for col in absolute_errors.keys():
            print(f"{col:<15} {actual_values[col]:>10.4f} {self.standard_values.get(col, 0.0):>10.4f} "
                f"{absolute_errors[col]:>12.4f} {self.weights.get(col, 1.0):>8.2f} "
                f"{weighted_errors[col]:>12.4f}")
        print("-" * 90)
        print(f"总仿真误差: {total_error:.4f}")

        # 保存结果到文件
        if output_file:
            results_df = pd.DataFrame({
                'Column': list(absolute_errors.keys()),
                'Actual_Value': [actual_values[col] for col in absolute_errors.keys()],
                'Standard_Value': [self.standard_values.get(col, 0.0) for col in absolute_errors.keys()],
                'Absolute_Error': [absolute_errors[col] for col in absolute_errors.keys()],
                'Weight': [self.weights.get(col, 1.0) for col in absolute_errors.keys()],
                'Weighted_Error': [weighted_errors[col] for col in absolute_errors.keys()]
            })
            results_df.loc['Total'] = ['-', '-', '-', '-', '-', total_error]
            results_df.to_csv(output_file, index=False)
            print(f"\n结果已保存到: {output_file}")
        
        return total_error, absolute_errors, weighted_errors
    
    def _parse_input_file(self) -> None:
        """解析输入文件，提取待优化参数"""
        
        with open(self.original_input_file, 'r') as f:
            original_lines = [line.rstrip() for line in f]
        
        parameters = []
        for i, line in enumerate(original_lines):
            if "#optimizer" in line:
                # 查找方括号范围标记
                start_bracket = line.find('[') #未找到返回-1
                end_bracket = line.find(']')
                if start_bracket != -1 and end_bracket != -1 and end_bracket > start_bracket:
                    # 提取括号内的范围字符串
                    range_str = line[start_bracket + 1:end_bracket]
                    # 分割最小值和最大值
                    if ':' in range_str:
                        min_str, max_str = range_str.split(':', 1) #1代表只分割一次
                        
                        try:
                            min_val = float(min_str)
                            max_val = float(max_str)
                            
                            # 获取下一行参数行
                            if i + 1 < len(original_lines):
                                param_line = original_lines[i + 1]
                                
                                # 查找等号位置
                                equal_sign = param_line.find('=')
                                if equal_sign != -1:
                                    # 提取参数名 (等号前的部分)
                                    base_name = param_line[:equal_sign].strip()
                                    
                                    # 提取参数值 (等号后的部分)
                                    value_str = param_line[equal_sign + 1:].strip()

                                    # 分割多个参数值
                                    values = value_str.split()

                                    # 为每个值创建参数项
                                    for idx, val in enumerate(values):
                                        try:
                                            current_value = float(val)

                                            # 添加到参数列表
                                            param_name = f"{base_name}[{idx}]"
                                            parameters.append({
                                                'name': param_name,
                                                'base_name': base_name,
                                                'value': current_value,
                                                'min': min_val,
                                                'max': max_val,
                                                'line_index': i + 1,
                                                'value_index': idx  # 值在行中的位置索引
                                            })

                                            # 提取扰动值（如果有指定）
                                            perturb_match = re.search(r'#perturb=([\d.]+)', line)
                                            if perturb_match:
                                                param_perturb = float(perturb_match.group(1))
                                            else:
                                                param_perturb = self.perturbation
                                            
                                            self.param_perturbations.append(param_perturb)

                                        except ValueError:
                                            print(f"警告: 无法解析参数值 '{value_str}'")
                        except ValueError:
                            print(f"警告: 无法解析范围 '{range_str}'")
        
        if not parameters:
            print("警告: 未找到任何可优化参数")
        
        self.parameters = parameters
        self.current_keyvalues = [p['value'] for p in parameters]
    
    @staticmethod
    def _clip_value(value: float, min_val: float, max_val: float) -> float:
        """确保参数值在指定范围内"""
        return max(min_val, min(value, max_val))

    def _update_parameters(self, new_values: List[float]) -> None:
        """根据新参数值更新输入文件"""
        print("\n更新输入文件参数...")
        
        with open(self.temp_input_file, 'r') as f:
            original_lines = [line.rstrip() for line in f]
        
        modified_lines = original_lines.copy()
        
        # 按行分组参数
        line_params = {}
        for param, new_value in zip(self.parameters, new_values):
            line_idx = param['line_index']
            if line_idx not in line_params:
                line_params[line_idx] = []
            line_params[line_idx].append((param['value_index'], new_value))
        
        # 更新所有标记的参数行
        for line_idx, params in line_params.items():
            if line_idx < len(modified_lines):
                old_line = modified_lines[line_idx]
                
                # 查找等号位置
                equal_sign = old_line.find('=')
                if equal_sign != -1:
                    # 分割等号前后的内容
                    prefix = old_line[:equal_sign + 1].strip()
                    values_str = old_line[equal_sign + 1:].strip()
                    
                    # 分割现有值
                    values = values_str.split()
                    
                    # 更新特定索引的值
                    for value_idx, new_value in params:
                        if value_idx < len(values):
                            # 保留原始值的格式
                            try:
                                if '.' in values[value_idx] or 'e' in values[value_idx].lower():
                                    values[value_idx] = f"{new_value:.6f}"
                                else:
                                    values[value_idx] = str(int(round(new_value)))
                            except:
                                values[value_idx] = f"{new_value:.6f}"
                    
                    # 构建新行
                    new_values_str = " ".join(values)
                    new_line = f"      {prefix} {new_values_str}"
                    modified_lines[line_idx] = new_line
                    print(f"更新行 {line_idx+1}: {old_line} -> {new_line}")
        
        # 写入临时文件
        with open(self.temp_input_file, 'w') as f:
            f.write("\n".join(modified_lines))
        print(f"参数已更新到临时文件: {self.temp_input_file}")
    
    def compute_error(self) -> float:
        """运行仿真并计算误差"""
        # 运行仿真
        success = self.run_simulation(input_file=self.temp_input_file)
        if not success:
            raise RuntimeError("仿真运行失败")
        
        # 查找最新的CSV文件
        csv_path = self._find_latest_csv(self.results_dir)
        if not csv_path:
            raise FileNotFoundError("未找到CSV结果文件")
        
        # 提取数据
        actual_values = self._extract_multiple_columns_last_values(csv_path)
        
        # 计算误差
        total_error, _, _ = self._calculate_total_simulation_error(
            actual_values,
            output_file=os.path.join(self.results_dir, "error_analysis.csv")
        )
        
        return total_error
    
    def optimize(self) -> None:
        """执行参数优化主循环"""
        # 将原始文件复制给临时文件
        shutil.copyfile(self.original_input_file, self.temp_input_file)
        print(f"\n已将原始输入文件复制到临时文件: {self.temp_input_file}")
        # 初始运行
        print("\n" + "="*50)
        print("开始优化过程")
        print("="*50)
        
        # 初始参数更新
        self._update_parameters(self.current_keyvalues)
        
        # 初始误差计算
        self.current_error = self.compute_error()
        print(f"\n初始误差: {self.current_error:.6f}")
        
        # 梯度下降优化
        for iteration in range(1, self.max_iter + 1):
            print("\n" + "="*50)
            print(f"迭代 {iteration}/{self.max_iter}")
            print("="*50)
            
            gradients = []

             # 使用中心差分法计算梯度
            for i, param in enumerate(self.parameters):
                print(f"\n计算参数 '{param['name']}' 的梯度...")
                perturb = self.param_perturbations[i]
                # 保存原始值
                orig_value = self.current_keyvalues[i]
                
                # 正向扰动
                self.current_keyvalues[i] = self._clip_value(
                    orig_value + perturb, 
                    param['min'],
                    param['max'])
                self._update_parameters(self.current_keyvalues)
                error_plus = self.compute_error()
                
                # 负向扰动
                self.current_keyvalues[i] = self._clip_value(
                    orig_value - perturb, 
                    param['min'],
                    param['max'])
                self._update_parameters(self.current_keyvalues)
                error_minus = self.compute_error()
                
                # 中心差分梯度
                gradient = (error_plus - error_minus) / (2 * perturb)
                gradients.append(gradient)
                
                # 恢复原始值
                self.current_keyvalues[i] = orig_value
            
            # 更新参数：θ = θ - η * ∇θ,在参数更新时添加尺度因子
            for i in range(len(self.current_keyvalues)):
                param = self.parameters[i]
                param_range = param['max'] - param['min']
                
                # 计算尺度感知的学习率
                scaled_lr = self.learning_rate * param_range
                
                # 更新参数
                new_val = self.current_keyvalues[i] - scaled_lr * gradients[i]
                self.current_keyvalues[i] = self._clip_value(new_val, param['min'], param['max'])
            
            # 用新参数计算误差
            self._update_parameters(self.current_keyvalues)
            new_error = self.compute_error()
            
            # 检查收敛
            error_reduction = abs(self.current_error - new_error)
            print(f"\n迭代 {iteration} 结果: "
                  f"前误差={self.current_error:.6f}, 新误差={new_error:.6f}, "
                  f"误差变化={error_reduction:.6f}")
            
            self.current_error = new_error
            
            # 检查是否满足停止条件
            if self.current_error < self.threshold:
                print(f"\n优化收敛! 误差变化 ({error_reduction:.6f}) 小于阈值 ({self.threshold})")
                break
        
        # 输出最终结果
        print("\n" + "="*50)
        print("优化完成!")
        print("="*50)
        print(f"最终误差: {self.current_error:.6f}")
        print("\n优化后的参数值:")
        for i, param in enumerate(self.parameters):
            print(f"{param['name']}: {self.current_keyvalues[i]}")
        
        # 保存最终输入文件
        final_input = os.path.join(self.results_dir, "optimized_final_input.xml")
        os.rename(self.temp_input_file, final_input)
        print(f"\n最终输入文件已保存到: {final_input}")


def main():
    # 配置参数
    config = {
        "sim_executable": "/home/huyu/RETA/reta",
        "input_file": "/home/huyu/RETA/ML/HTTF_SAMall_steady9.xml",
        "results_dir": "/home/huyu/RETA/ML/RESULT",
        "columns_name": [
            "cooled_center_low:outlet:mass",
            "cooled_1_low:outlet:mass",
            "cooled_2_low:outlet:mass",
            "cooled_3_low:outlet:mass",
            "cooled_4_low:outlet:mass",
            "cooled_5_low:outlet:mass",
            "cooled_6_low:outlet:mass",
            "cooled_7_low:outlet:mass",
            "cooled_8_low:outlet:mass",
            "cooled_9_low:outlet:mass",
            "cooled_side_low:outlet:mass",
            # "cooled_center_low:T_out",
            # "cooled_1_low:T_out",
            # "cooled_2_low:T_out",
            # "cooled_3_low:T_out",
            # "cooled_4_low:T_out",
            # "cooled_5_low:T_out",
            # "cooled_6_low:T_out",
            # "cooled_7_low:T_out",
            # "cooled_8_low:T_out",
            # "cooled_9_low:T_out",
            # "cooled_side_low:T_out"
        ],
        "standard_values": {
            "cooled_center_low:outlet:mass": 0.027,
            "cooled_1_low:outlet:mass": 0.024,
            "cooled_2_low:outlet:mass": 0.042,
            "cooled_3_low:outlet:mass": 0.079,
            "cooled_4_low:outlet:mass": 0.092,
            "cooled_5_low:outlet:mass": 0.092,
            "cooled_6_low:outlet:mass": 0.104,
            "cooled_7_low:outlet:mass": 0.117,
            "cooled_8_low:outlet:mass": 0.112,
            "cooled_9_low:outlet:mass": 0.119,
            "cooled_10_low:outlet:mass": 0.066,
            "cooled_11_low:outlet:mass": 0.039,
            "cooled_side_low:outlet:mass": 0.096,
            # "cooled_center_low:T_out": 564,
            # "cooled_1_low:T_out": 951,
            # "cooled_2_low:T_out": 976,
            # "cooled_3_low:T_out": 955,
            # "cooled_4_low:T_out": 960,
            # "cooled_5_low:T_out": 963,
            # "cooled_6_low:T_out": 964,
            # "cooled_7_low:T_out": 965,
            # "cooled_8_low:T_out": 963,
            # "cooled_9_low:T_out": 951,
            # "cooled_10_low:T_out": 981,
            # "cooled_11_low:T_out": 958,
            # "cooled_side_low:T_out": 625
        },
        "weights": {
            "cooled_center_low:outlet:mass": 1.0,
            "cooled_1_low:outlet:mass": 1.0,
            "cooled_2_low:outlet:mass": 1.0,
            "cooled_3_low:outlet:mass": 1.0,
            "cooled_4_low:outlet:mass": 1.0,
            "cooled_5_low:outlet:mass": 1.0,
            "cooled_6_low:outlet:mass": 1.0,
            "cooled_7_low:outlet:mass": 1.0,
            "cooled_8_low:outlet:mass": 1.0,
            "cooled_9_low:outlet:mass": 1.0,
            "cooled_side_low:outlet:mass": 1.0,
            # "cooled_center_low:T_out": 0.001,
            # "cooled_1_low:T_out": 0.001,
            # "cooled_2_low:T_out": 0.001,
            # "cooled_3_low:T_out": 0.001,
            # "cooled_4_low:T_out": 0.001,
            # "cooled_5_low:T_out": 0.001,
            # "cooled_6_low:T_out": 0.001,
            # "cooled_7_low:T_out": 0.001,
            # "cooled_8_low:T_out": 0.001,
            # "cooled_9_low:T_out": 0.001,
            # "cooled_side_low:T_out": 0.001
        },
        "max_iter": 200,
        "perturbation": 1,
        "threshold": 0.005,
        "learning_rate": 1
    }
    
    # 创建优化仿真对象
    optimizer = OptimizationSimulation(**config)
    
    # 执行优化
    optimizer.optimize()

if __name__ == "__main__":
    main()