"""
自动微分工具模块
用于PINN中计算物理约束的时间导数
"""

import torch
import torch.nn as nn


class AutoDiffUtils:
    """自动微分工具类"""
    
    @staticmethod
    def compute_time_derivative(output, input_time, create_graph=True, retain_graph=True):
        """
        计算输出关于时间的导数
        
        Args:
            output: 网络输出 [batch, output_dim]
            input_time: 时间输入 [batch, 1] (需要requires_grad=True)
            create_graph: 是否创建计算图
            retain_graph: 是否保留计算图
            
        Returns:
            derivative: 时间导数 [batch, output_dim]
        """
        # 确保时间输入需要梯度
        if not input_time.requires_grad:
            input_time = input_time.requires_grad_(True)
        
        # 计算每个输出维度关于时间的导数
        derivatives = []
        
        for i in range(output.shape[1]):
            grad = torch.autograd.grad(
                outputs=output[:, i],
                inputs=input_time,
                grad_outputs=torch.ones_like(output[:, i]),
                create_graph=create_graph,
                retain_graph=retain_graph if i < output.shape[1] - 1 else retain_graph
            )[0]
            derivatives.append(grad)
        
        # 拼接所有导数
        derivative = torch.cat(derivatives, dim=-1)
        
        return derivative
    
    @staticmethod
    def compute_jacobian(output, input_var):
        """
        计算Jacobian矩阵
        
        Args:
            output: 输出 [batch, output_dim]
            input_var: 输入 [batch, input_dim]
            
        Returns:
            jacobian: Jacobian矩阵 [batch, output_dim, input_dim]
        """
        batch_size = output.shape[0]
        output_dim = output.shape[1]
        input_dim = input_var.shape[1]
        
        jacobian = torch.zeros(batch_size, output_dim, input_dim, 
                              device=output.device, dtype=output.dtype)
        
        for i in range(output_dim):
            grad = torch.autograd.grad(
                outputs=output[:, i],
                inputs=input_var,
                grad_outputs=torch.ones_like(output[:, i]),
                create_graph=True,
                retain_graph=True
            )[0]
            jacobian[:, i, :] = grad
        
        return jacobian
    
    @staticmethod
    def compute_hessian(output, input_var):
        """
        计算Hessian矩阵
        
        Args:
            output: 输出 [batch, 1]
            input_var: 输入 [batch, input_dim]
            
        Returns:
            hessian: Hessian矩阵 [batch, input_dim, input_dim]
        """
        # 先计算一阶导数
        first_grad = torch.autograd.grad(
            outputs=output,
            inputs=input_var,
            grad_outputs=torch.ones_like(output),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # 计算二阶导数
        input_dim = input_var.shape[1]
        batch_size = input_var.shape[0]
        
        hessian = torch.zeros(batch_size, input_dim, input_dim,
                             device=output.device, dtype=output.dtype)
        
        for i in range(input_dim):
            second_grad = torch.autograd.grad(
                outputs=first_grad[:, i],
                inputs=input_var,
                grad_outputs=torch.ones_like(first_grad[:, i]),
                create_graph=True,
                retain_graph=True
            )[0]
            hessian[:, i, :] = second_grad
        
        return hessian


class PhysicsLossComputer:
    """物理损失计算器"""
    
    def __init__(self, config):
        """
        Args:
            config: 配置字典
        """
        self.config = config
        self.GM = config.get('GM', 3.986004418e14)
        self.c = config.get('c', 299792458.0)
        self.omega_e = config.get('earth_rotation_rate', 7.2921159e-5)
        
    def compute_orbital_dynamics_loss(self, state, state_derivatives):
        """
        计算轨道动力学损失
        
        Args:
            state: 状态 [batch, 6] (x, y, z, vx, vy, vz)
            state_derivatives: 状态导数 [batch, 6]
            
        Returns:
            loss: 轨道动力学损失
        """
        # 位置和速度
        r = state[:, 0:3]
        v = state[:, 3:6]
        
        # 预测的加速度
        a_pred = state_derivatives[:, 3:6]
        
        # 物理加速度 (二体问题)
        r_norm = torch.norm(r, dim=-1, keepdim=True)
        a_gravity = -self.GM * r / (r_norm ** 3)
        
        # 速度导数应该等于预测的速度
        v_pred = state_derivatives[:, 0:3]
        v_residual = v_pred - v
        
        # 加速度残差
        a_residual = a_pred - a_gravity
        
        # 总损失
        loss = torch.mean(v_residual ** 2) + torch.mean(a_residual ** 2)
        
        return loss
    
    def compute_geometry_loss(self, user_pos, sat_pos, pseudorange_meas, 
                             clk_user, clk_sat, corrections=None):
        """
        计算几何约束损失
        
        Args:
            user_pos: 用户位置 [batch, 3]
            sat_pos: 卫星位置 [batch, num_sat, 3]
            pseudorange_meas: 伪距观测 [batch, num_sat]
            clk_user: 用户钟差 [batch, 1]
            clk_sat: 卫星钟差 [batch, num_sat]
            corrections: 改正项字典 (可选)
            
        Returns:
            loss: 几何约束损失
        """
        # 几何距离
        diff = sat_pos - user_pos.unsqueeze(1)
        geom_range = torch.norm(diff, dim=-1)
        
        # 钟差改正
        clk_correction = self.c * (clk_user - clk_sat)
        
        # 模型伪距
        rho_model = geom_range + clk_correction
        
        # 添加其他改正项
        if corrections is not None:
            if 'iono' in corrections:
                rho_model = rho_model + corrections['iono']
            if 'tropo' in corrections:
                rho_model = rho_model + corrections['tropo']
            if 'sagnac' in corrections:
                rho_model = rho_model + corrections['sagnac']
        
        # 残差
        residual = pseudorange_meas - rho_model
        
        # 损失 (Huber损失，鲁棒)
        loss = torch.mean(self.huber_loss(residual, delta=10.0))
        
        return loss
    
    def compute_ins_dynamics_loss(self, state, state_derivatives, imu_data):
        """
        计算惯导动力学损失
        
        Args:
            state: 状态 [batch, state_dim]
            state_derivatives: 状态导数 [batch, state_dim]
            imu_data: IMU数据 [batch, 6] (ax, ay, az, gx, gy, gz)
            
        Returns:
            loss: 惯导动力学损失
        """
        # 提取状态
        # 假设状态格式: [x, y, z, vx, vy, vz, q0, q1, q2, q3, ...]
        v = state[:, 3:6]
        q = state[:, 6:10]
        
        # 提取IMU数据
        f_b = imu_data[:, 0:3]  # 比力
        omega_b = imu_data[:, 3:6]  # 角速度
        
        # 四元数转DCM
        C_b_n = self.quat_to_dcm(q)
        
        # 重力 (简化)
        g_n = torch.tensor([0, 0, -9.81], device=state.device, dtype=state.dtype)
        g_n = g_n.unsqueeze(0).expand(state.shape[0], -1)
        
        # 速度动力学
        dv_dt_pred = state_derivatives[:, 3:6]
        dv_dt_phy = torch.bmm(C_b_n, f_b.unsqueeze(-1)).squeeze(-1) + g_n
        
        loss_v = torch.mean((dv_dt_pred - dv_dt_phy) ** 2)
        
        # 姿态动力学 (简化)
        dq_dt_pred = state_derivatives[:, 6:10]
        # 这里应该实现完整的四元数微分方程，简化处理
        loss_q = torch.mean(dq_dt_pred ** 2) * 0.01  # 占位
        
        loss = loss_v + loss_q
        
        return loss
    
    @staticmethod
    def huber_loss(residual, delta=1.0):
        """
        Huber损失 (鲁棒损失函数)
        
        Args:
            residual: 残差
            delta: 阈值
            
        Returns:
            loss: Huber损失
        """
        abs_residual = torch.abs(residual)
        quadratic = torch.min(abs_residual, torch.tensor(delta, device=residual.device))
        linear = abs_residual - quadratic
        loss = 0.5 * quadratic ** 2 + delta * linear
        return loss
    
    @staticmethod
    def quat_to_dcm(q):
        """
        四元数转方向余弦矩阵
        
        Args:
            q: 四元数 [batch, 4] (q0, q1, q2, q3)
            
        Returns:
            dcm: 方向余弦矩阵 [batch, 3, 3]
        """
        q0, q1, q2, q3 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        
        batch_size = q.shape[0]
        dcm = torch.zeros(batch_size, 3, 3, device=q.device, dtype=q.dtype)
        
        dcm[:, 0, 0] = 1 - 2 * (q2**2 + q3**2)
        dcm[:, 0, 1] = 2 * (q1*q2 - q0*q3)
        dcm[:, 0, 2] = 2 * (q1*q3 + q0*q2)
        
        dcm[:, 1, 0] = 2 * (q1*q2 + q0*q3)
        dcm[:, 1, 1] = 1 - 2 * (q1**2 + q3**2)
        dcm[:, 1, 2] = 2 * (q2*q3 - q0*q1)
        
        dcm[:, 2, 0] = 2 * (q1*q3 - q0*q2)
        dcm[:, 2, 1] = 2 * (q2*q3 + q0*q1)
        dcm[:, 2, 2] = 1 - 2 * (q1**2 + q2**2)
        
        return dcm


if __name__ == '__main__':
    # 测试自动微分
    print("测试自动微分工具...")
    
    # 创建简单的网络
    net = nn.Sequential(
        nn.Linear(2, 10),
        nn.Tanh(),
        nn.Linear(10, 3)
    )
    
    # 输入
    t = torch.randn(5, 1, requires_grad=True)
    x = torch.randn(5, 1)
    input_data = torch.cat([x, t], dim=1)
    
    # 前向传播
    output = net(input_data)
    
    # 计算时间导数
    derivative = AutoDiffUtils.compute_time_derivative(output, t)
    
    print(f"输出形状: {output.shape}")
    print(f"导数形状: {derivative.shape}")
    print("自动微分测试通过!")

