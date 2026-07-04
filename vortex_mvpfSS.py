import taichi as ti

#Wind Tunnel Karman Vortex 시뮬레이션 코드
#키보드 esc 기능 추가
#마우스 좌클릭 & 우클릭 기능 추가
#Velocity field & Smoke field 중 표시할 벡터장 선택 기능 추가
#Pressure field 표시 기능 추가
#Particle Fluid Simulation 추가
#Split Screen 기능 추가

ti.init(arch=ti.gpu)

N = 450     #Grid size
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(N*2, N*2)) #화면 출력용 픽셀버퍼

#region : 기본 변수 & 설정
#Scalar variables
dt = 0.01               #프레임 별 시간 간격
viscosity = 0     #유체 벡터장 점성 계수
diffusion = 0.000      #연기 확산 계수
dissipation = 0.000    #연기 감쇠 계수
windForce = 150.0      #오른쪽으로 부는 바람의 힘
sinSpeed = 5.0         #연기 주입을 위한 사인 함수의 주기
sinForce = 10.0        #연기 주입을 위한 사인 함수의 크기
velocity_space = 13    #속도 벡터장 렌더링 시 벡터의 간격 

#Grid variables(SOA 구조)
u0 = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 1프레임 전 벡터장
u1 = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 현재 벡터장
u_source = ti.Vector.field(2, dtype=ti.f32, shape=(N, N)) #유체의 속도에 대한 1프레임 전 벡터장 원본 보관함. (Diffusion에서 사용)

s0 = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 1프레임 전 벡터장
s1 = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 현재 벡터장
s_source = ti.Vector.field(3, dtype=ti.f32, shape=(N, N)) #연기의 RGB 값에 대한 1프레임 전 벡터장 원본 보관함. (Diffusion에서 사용) 

pressure = ti.field(dtype=ti.f32, shape=(N, N)) #압력 스칼라장
presusre_jacobi = ti.field(dtype=ti.f32, shape=(N, N)) #Project의 Jacobi Iteration을 위한 임시 압력 스칼라장
divergence = ti.field(dtype=ti.f32, shape=(N, N)) #발산 스칼라장

#Circle, radius
cx = ti.field(dtype=ti.f32, shape=())   #원의 중심 x좌표
cy = ti.field(dtype=ti.f32, shape=())   #원의 중심 y좌표
cx[None] = N * 0.2              #원의 중심 x좌표
cy[None] = N * 0.5              #원의 중심 y좌표
radius = 10                #반지름

rmb_x = ti.field(dtype=ti.f32, shape=())   #마우스 오른쪽 버튼 클릭 시 원의 중심 x좌표
rmb_y = ti.field(dtype=ti.f32, shape=())   #마우스 오른쪽 버튼 클릭 시 원의 중심 y좌표
rmb_radius = ti.field(dtype=ti.f32, shape=())   #마우스 오른쪽 버튼 클릭 시 원의 반지름
rmb_x[None] = -1000              #마우스 오른쪽 버튼 클릭 시 원의 중심 x좌표
rmb_y[None] = -1000              #마우스 오른버튼 클릭 시 원의 중심 y좌표
rmb_radius[None] = 0.0              #마우스 오른쪽 버튼 클릭 시 원의 반지름

#Particle
num_particles = 1000   #입자 수
particles = ti.Vector.field(2, dtype=ti.f32, shape=num_particles) #입자 위치 벡터장
#endregion



#region : 보조함수
#Divergence Computation
@ti.kernel
def divergence_compute(u1: ti.template(), divergence: ti.template()):   #발산 스칼라장 계산
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        a = i - 1     #이전 x 좌표
        b = i + 1     #다음 x 좌표
        
        c = j - 1     #이전 y 좌표
        d = j + 1     #다음 y 좌표
        
        dx = u1[b, j][0] - u1[a, j][0]  #x축 속도 변화량
        dy = u1[i, d][1] - u1[i, c][1]  #y축 속도 변화량
        
        divergence[i, j] = 0.5 * (dx + dy)  #[i,j] 위치에서의 발산 스칼라값

#Gradient Computation
@ti.kernel
def gradient_compute(pressure: ti.template(), u1: ti.template()):     #푸아송 연산 후 압력 스칼라장 계산
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        a = i - 1     #이전 x 좌표
        b = i + 1     #다음 x 좌표
        
        c = j - 1     #이전 y 좌표
        d = j + 1     #다음 y 좌표
        
        dx_pressure = (pressure[b, j] - pressure[a, j]) * 0.5  #x축 압력 변화량
        dy_pressure = (pressure[i, d] - pressure[i, c]) * 0.5  #y축 압력 변화량
        
        u1[i, j].x -= dx_pressure   #[i,j] 위치에서의 x축 속도 보정
        u1[i, j].y -= dy_pressure   #[i,j] 위치에서의 y축 속도 보정
        
#Jacobi pressure
@ti.kernel
def jacobi_pressure(pressure: ti.template(), pressure_jacobi: ti.template(), divergence: ti.template()):    #라플라시안 계산을 위한 Jacobi Iteration
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        a = i - 1     #이전 x 좌표
        b = i + 1     #다음 x 좌표
        
        c = j - 1     #이전 y 좌표
        d = j + 1     #다음 y 좌표
        
        dist_to_sphere = ti.sqrt((i - cx[None]) ** 2 + (j - cy[None]) ** 2) #원의 중심으로부터 거리 측정
        dist_to_sphere_rmb = ti.sqrt((i - rmb_x[None]) ** 2 + (j - rmb_y[None]) ** 2) #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터 거리 측정
        if dist_to_sphere <= radius:   #원의 중심으로부터의 거리가 반지름 이하라면
            pressure_jacobi[i, j] = 0.0   #장애물 원 내부에서는 압력 스칼라값 0으로 초기화
            continue   #장애물 원 내부에서는 Jacobi Iteration 수행하지 않음
        if dist_to_sphere_rmb <= rmb_radius[None]:   #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터의 거리가 반지름 이하라면
            pressure_jacobi[i, j] = 0.0   #장애물 원 내부에서는 압력 스칼라값 0으로 초기화
            continue   #장애물 원 내부에서는 Jacobi Iteration 수행하지 않음
        
        #상하좌우 네 방향의 압력 스칼라값을 가져옴
        p_a = pressure[a,j]
        p_b = pressure[b,j]
        p_c = pressure[i,c]
        p_d = pressure[i,d]
        
        #상하좌우의 좌표가 장애물 원 내부에 있는지 확인하고, 내부라면 현재 위치의 압력 스칼라값으로 설정
        #원의 내부가 나의 압력 스칼라장을 반사하면, 압력이 원 안에서 밖으로 반사된다. 
        if ti.sqrt((a - cx[None]) ** 2 + (j - cy[None]) ** 2) <= radius:   #이전 x 좌표가 장애물 원 내부라면 
            p_a = pressure[i, j]   #이전 x 좌표의 압력 스칼라값을 현재 위치의 압력 스칼라값으로 설정
        if ti.sqrt((b - cx[None]) ** 2 + (j - cy[None]) ** 2) <= radius:   #다음 x 좌표가 장애물 원 내부라면
            p_b = pressure[i, j]   #다음 x 좌표의 압력 스칼라값을 현재 위치의 압력 스칼라값으로 설정
        if ti.sqrt((i - cx[None]) ** 2 + (c - cy[None]) ** 2) <= radius:   #이전 y 좌표가 장애물 원 내부라면
            p_c = pressure[i, j]   #이전 y 좌표의 압력 스칼라값을 현재 위치의 압력 스칼라값으로 설정
        if ti.sqrt((i - cx[None]) ** 2 + (d - cy[None]) ** 2) <= radius:   #다음 y 좌표가 장애물 원 내부라면
            p_d = pressure[i, j]   #다음 y 좌표의 압력 스칼라값을 현재 위치의 압력 스칼라값으로 설정
        
        pressure_jacobi[i, j] = (p_a + p_b + p_c + p_d - divergence[i, j]) * 0.25   #[i,j] 위치에서의 압력 스칼라값 계산

        
#Jacobi diffusion for viscosity and smoke diffusion
@ti.kernel
def jacobi_diffusion(x_old: ti.template(), x_new: ti.template(), x_source: ti.template(), alpha: ti.f32, beta: ti.f32): #점성과 연기 확산을 위한 Jacobi Iteration
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        a = i - 1     #이전 x 좌표
        b = i + 1     #다음 x 좌표
        
        c = j - 1     #이전 y 좌표
        d = j + 1     #다음 y 좌표
        
        x_sum = x_old[a, j] + x_old[b, j] + x_old[i, c] + x_old[i, d]  #[i,j] 위치에서의 주변 4방향 값 합
        x_new[i, j] = (x_source[i, j] + alpha * x_sum) * beta   #[i,j] 위치에서의 새로운 값 계산
        
#copy function for x_source
@ti.kernel
def copy_field(x1: ti.template(), x0: ti.template()):  #x1에 x0 복사
    for i, j in x1:
        x1[i, j] = x0[i, j]   #x0의 값을 x1에 복사    
        
#Bilinear Interpolation
@ti.func
def bilerp(x: ti.template(), pos: ti.template()):  #씽선형 보간법
    #음수 방지를 위한 확실한 floor
    x0_f = ti.floor(pos[0]) 
    y0_f = ti.floor(pos[1]) 
    
    x0 = int(x0_f)  #x 좌표의 왼쪽 정수
    x1 = x0 + 1       #x 좌표의 오른쪽 정수
    y0 = int(y0_f)  #y 좌표의 아래쪽 정수
    y1 = y0 + 1       #y 좌표의 위쪽 정수
    
    tx = pos[0] - x0_f   #x 좌표에서의 보간 비율
    ty = pos[1] - y0_f   #y 좌표에서의 보간 비율
    
    #좌표가 그리드 범위를 벗어나지 않도록 제한
    x0 = ti.max(0, ti.min(x0, N - 1))
    x1 = ti.max(0, ti.min(x1, N - 1))
    y0 = ti.max(0, ti.min(y0, N - 1))
    y1 = ti.max(0, ti.min(y1, N - 1))
    
    #쌍선형 보간법 계산
    f00 = x[x0, y0]  #[x0,y0]에서의 벡터값
    f10 = x[x1, y0]  #[x1,y0]에서의 벡터값
    f01 = x[x0, y1]  #[x0,y1]에서의 벡터값
    f11 = x[x1, y1]  #[x1,y1]에서의 벡터값
    

    
    return (f00 * (1 - tx) * (1 - ty) + f10 * tx * (1 - ty) + f01 * (1 - tx) * ty + f11 * tx * ty)   #보간된 값 반환
#endregion



#region : 주요 시뮬레이션 함수
#AddForce
@ti.kernel
def addForce(u1: ti.template(), s1: ti.template(), sim_time: ti.f32): #연기 발생점에 힘 추가
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        if i < 50:   #왼쪽 벽면에서 오른쪽으로 힘 주입
            u1[i, j].x = windForce   #왼쪽에서 오른쪽으로 힘 주입

            edge_mask = ti.sin((j / N) * 3.14159)   #상하 벽면에서 힘이 약해지도록 사인 함수로 마스크 생성
            u1[i, j].y = ti.sin(sim_time * sinSpeed)  * sinForce * edge_mask   #y축 속도는 사인 함수로 설정

        if (j // 6) % 2 == 0:
            s1[0, j] = ti.Vector([0.9, 0.8, 0.7])
            s1[1, j] = ti.Vector([0.9, 0.8, 0.7])
            s1[2, j] = ti.Vector([0.9, 0.8, 0.7])             

#Transport
@ti.kernel
def transport(x0: ti.template(), u1: ti.template(), x_source: ti.template(), dt: ti.f32):  #1프레임 전 벡터의 advection
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        pos = ti.Vector([i, j]) - dt * u1[i, j]   #[i,j] 위치에서의 이전 위치 계산
        x_source[i, j] = bilerp(x0, pos)   #[i,j] 위치에서의 보간된 값 계산
    
#Transport for both velocity and smoke
@ti.kernel
def transport_both(u0: ti.template(), u1: ti.template(), s0: ti.template(), s1: ti.template(), dt: ti.f32):  #속도 벡터장과 연기 벡터장에 대한 advection
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        pos = ti.Vector([i, j]) - dt * u1[i, j]   #[i,j] 위치에서의 이전 위치 계산
        u1[i, j] = bilerp(u0, pos)   #[i,j] 위치에서의 보간된 속도 벡터값 계산
        s1[i, j] = bilerp(s0, pos)   #[i,j] 위치에서의 보간된 연기 벡터값 계산     
        
#Diffuse(Viscosity)
def diffuse(x_old: ti.template(), x_new: ti.template(), x_source: ti.template(), diff: ti.f32, dt: ti.f32):  #점성 및 연기 확산
    alpha = diff * dt * N * N   #Jacobi Iteration을 위한 alpha 계산
    beta = 1.0 / (1.0 + 4.0 * alpha)        #Jacobi Iteration을 위한 beta 계산
    
    for _ in range(20):   #20번 반복하여 Jacobi Iteration 수행
        jacobi_diffusion(x_old, x_new, x_source, alpha, beta)   #[i,j] 위치에서의 새로운 값 계산
        x_new, x_old = x_old, x_new   #x_new와 x_old를 교환하여 다음 반복에서 사용
        
    x_new, x_old = x_old, x_new   #마지막 반복 후 x_new와 x_old를 교환하여 최종 결과를 x_new에 저장
        
#Project
def project(u1: ti.template(), pressure: ti.template(), pressure_jacobi: ti.template(), divergence: ti.template()):  #발산 제거
    divergence_compute(u1, divergence)   #발산 스칼라장 계산
    
    pressure.fill(0.0)          #압력 스칼라장 초기화
    pressure_jacobi.fill(0.0)   #임시 압력 스칼라장 초기화
    
    #fps 향상을 위해 반복 횟수 40 -> 20으로 감소
    for _ in range(20):   #40번 반복하여 Jacobi Iteration 수행
        jacobi_pressure(pressure, pressure_jacobi, divergence)   #발산 스칼라장을 이용해 압력 스칼라값 계산
        pressure, pressure_jacobi = pressure_jacobi, pressure    #pressure와 pressure_jacobi를 교환하여 다음 반복에서 사용
        boundary_pressure(pressure)      #pressure 벡터장의 바운더리 처리
        
    gradient_compute(pressure, u1)   #푸아송 연산 후 압력 스칼라장 이용해 속도 벡터장 수정

#Dissipate
@ti.kernel
def dissipate(s1: ti.template(), dissipation: ti.f32, dt: ti.f32):  #연기 감쇠
    for i, j in ti.ndrange((1, N - 1), (1, N - 1)):
        s1[i, j] *= 1/(1.0 + dissipation * dt)   #[i,j] 위치에서의 연기 감쇠 

#boundary
@ti.kernel
def boundary(x: ti.template()): #일반 경계 조건
    for j in range(N):
        x[0,j] = x[1,j]
        x[N-1,j] = x[N - 2, j]
    
    for i in range(N):
        x[i,0] = x[i,1]
        x[i,N-1] = x[i,N-2]

#Boundary for smoke
@ti.kernel
def boundary_smoke(x: ti.template()):  #연기 전용 경계 조건
    for j in range(N):  #좌우 벽면 처리 : x축 고정, y축에 대해 루프
        x[0, j] = 0.0           #왼쪽 경계 : 0
        x[N - 1, j] = x[N - 2, j]   #오른쪽 경계 : 왼쪽 값 복사
            
    for i in range(N):  #상하 벽면 처리 : y축 고정, x축에 대해 루프
        x[i, 0] = 0.0          #아래쪽 경계 : 0
        x[i, N - 1] = 0.0      #위쪽 경계 : 0
        
#Boundary for velocity
@ti.kernel
def boundary_velocity(u: ti.template()):    #속도 전용 경계 조건 : 맨 위와 맨 아래의 y축 속도 삭제
    for j in range(N):
        u[0,j] = u[1,j]
        u[N-1,j] = u[N-2,j]
    
    for i in range(N):
        u[i,0] = ti.Vector([u[i,1].x, 0.0])
        u[i,N-1] = ti.Vector([u[i,N-2].x, 0.0])
        
#Boundary for both velocity and smoke
@ti.kernel
def boundary_both(u: ti.template(), s: ti.template()):  #속도와 연기 전용 경계 조건
    for j in range(N):
        u[0,j] = u[1,j]
        u[N-1,j] = u[N-2,j]
        s[0,j] = 0.0
        s[N-1,j] = s[N-2,j]
    
    for i in range(N):
        u[i,0] = ti.Vector([u[i,1].x, 0.0])
        u[i,N-1] = ti.Vector([u[i,N-2].x, 0.0])
        s[i,0] = 0.0
        s[i,N-1] = 0.0

#Boundary for both velocity and smoke
@ti.kernel
def boundary_both_addForce(u: ti.template(), s: ti.template(), sim_time: ti.f32):  #속도와 연기 전용 경계 조건
    for j in range(N):
        edge_mask = ti.sin((j / N) * 3.14159)   #상하 벽면에서 힘이 약해지도록 사인 함수로 마스크 생성
        u[0,j] = ti.Vector([windForce, ti.sin(sim_time * sinSpeed)  * sinForce * edge_mask]) #왼쪽에서 오른쪽으로 힘 주입, y축 속도는 사인 함수로 설정
        
        if (j // 6) % 2 == 0:  #연기 주입 주기
            s1[0, j] = ti.Vector([0.9, 0.8, 0.7])   #연기 주입
        else:
            s1[0, j] = ti.Vector([0.0, 0.0, 0.0])   #아님 그냥 검은색
        
        u[N-1,j] = u[N-2,j] #오른쪽은 왼쪽 값 복사
        s[N-1,j] = s[N-2,j] #오른쪽은 왼쪽 값 복사
    
    for i in range(N):
        u[i,0] = ti.Vector([u[i,1].x, 0.0])
        u[i,N-1] = ti.Vector([u[i,N-2].x, 0.0])
        s[i,0] = 0.0
        s[i,N-1] = 0.0

#Boundary for pressure
@ti.kernel
def boundary_pressure(pressure: ti.template()): #압력 전용 경계 조건 : 오른쪽 벽면의 압력 = 0
    for j in range(N):
        pressure[0,j] = pressure[1,j]
        pressure[N-1,j] = 0.0
    
    for i in range(N):
        pressure[i,0] = pressure[i,1]
        pressure[i,N-1] = pressure[i,N-2]

#obstacle
@ti.kernel
def obstacle(u1: ti.template()): #장애물 불가침 처리
    for i, j in ti.ndrange((1, N-1), (1, N-1)):
        dist_to_sphere = ti.sqrt((i - cx[None]) ** 2 + (j - cy[None]) ** 2) #원의 중심으로부터 거리 측정
        dist_to_sphere_rmb = ti.sqrt((i - rmb_x[None]) ** 2 + (j - rmb_y[None]) ** 2) #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터 거리 측정
        
        if dist_to_sphere <= radius:   #원의 중심으로부터의 거리가 반지름 이하라면
            u1[i, j] = ti.Vector([0.0, 0.0])   #현재 속도 벡터장 값 0으로 초기화
            continue   #장애물 원 내부에서는 속도 벡터장 수정하지 않음
        if dist_to_sphere_rmb <= rmb_radius[None]:   #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터의 거리가 반지름 이하라면
            u1[i, j] = ti.Vector([0.0, 0.0])   #현재 속도 벡터장 값 0으로 초기화
            continue   #장애물 원 내부에서는 속도 벡터장 수정하지 않음
           
#Render
@ti.kernel
def render(velocity_space: ti.i32):  #렌더링 모드에 따라 픽셀버퍼에 색상값 저장
    for i, j in pixels:
        sim_i, sim_j = i % N, j % N   #렌더링 시 i와 j 좌표를 N으로 나눈 나머지로 설정하여, 위쪽 및 아래쪽 화면에 렌더링 시에도 동일한 값을 가져오도록 함
        
        if i < N and j >= N: #연기 벡터장 렌더링
            pixels[i, j] = s1[sim_i, sim_j]
        
        elif i >= N and j >= N: #속도 벡터장 렌더링
            pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])   #매 프레임 배경을 검은색으로 초기화
            
            center_x = sim_i // velocity_space * velocity_space + velocity_space // 2   #중심 grid의 x좌표
            center_y = sim_j // velocity_space * velocity_space + velocity_space // 2   #중심 y좌표
            
            center_x = ti.max(0, ti.min(center_x, N- 1))   #중심 grid의 x좌표 제한
            center_y = ti.max(0, ti.min(center_y, N- 1))   #중심 grid의 y좌표 제한
            
            vector = u1[center_x, center_y]   #중심 grid의 속도 벡터값
            speed = ti.sqrt(vector[0] ** 2 + vector[1] ** 2)   #중심 gird의 벡터 크기
            
            dx = sim_i - center_x   #로컬 grid의 중심으로부터 x좌표 차이
            dy = sim_j - center_y   #로컬 grid의 중심으로부터 y좌표 차이
            
            dist = ti.sqrt(dx ** 2 + dy ** 2)   #로컬 벡터의 중심으로부터 거리
            
            if speed < 0.1: #속도가 굉잫이 작으면
                if dist < 1.0:   #속도 벡터장 렌더링 시 벡터의 중심에서의 거리 < 1.0이면
                    pixels[i, j] = ti.Vector([0.9, 0.9, 0.9])   #회색으로 렌더링
            else:
                center_dir_x = vector.x / speed   #중심 벡터의 x축 방향 벡터
                center_dir_y = vector.y / speed   #중심 벡터의 y축 방향 벡터
                
                proj_length = dx * center_dir_x + dy * center_dir_y   #로컬 벡터의 중심으로부터의 투영 길이
                proj_width = dx * center_dir_y - dy * center_dir_x   #로컬 벡터의 중심으로부터의 투영 너비
                
                max_len = velocity_space * 0.9 #속도 벡터장 렌더링 시 벡터의 최대 길이
                stick_len = ti.min(speed, max_len)   #속도 벡터장 렌더링 시 벡터의 길이 제한
                
                if 0.0 <= proj_length <= stick_len and ti.abs(proj_width) <= 1.0:   #로컬 벡터의 중심으로부터의 투영 길이가 0~벡터 길이 사이이고, 투영 너비가 1.0보다 작으면
                    pixels[i, j] = ti.Vector([0.9, 0.9, 0.9])   #회색으로 렌더링
        
        if i < N and j < N: #압력장 렌더링
            p = pressure[i, sim_j] * 0.05   #[i,j] 위치에서의 압력 스칼라값
            
            r = 0.0
            g = 0.0
            b = 0.0
            
            pixels[i, j] = ti.Vector([1.0, 1.0, 1.0])   #배경을 검은색으로 초기화
            if p > 0:   #압력 스칼라값이 양수이면
                r = 1.0
                g = ti.max(0.0, 1.0 - p)   #압력 스칼라값이 클수록 초록색 감소
                b = ti.max(0.0, 1.0 - p)   #압력 스칼라값이 클수록 파란색 감소
            else:   #압력 스칼라값이 음수이면
                r = ti.max(0.0, 1.0 + p)   #압력 스칼라값이 작을수록 빨간색 감소
                g = ti.max(0.0, 1.0 + p)   #압력 스칼라값이 작을수록 초록색 감소
                b = 1.0     
                
            # pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])   #배경을 검은색으로 초기화
            # if p > 0:   #압력 스칼라값이 양수이면
            #     r = p
            #     g = 0.0
            #     b = 0.0
            # else:   #압력 스칼라값이 음수이면
            #     r = 0.0
            #     g = 0.0
            #     b = -p 
            
            pixels[i, j] = ti.Vector([r, g, b])   #RGB 색상으로 렌더링
            
        if i >= N and j < N: #Fluid Sim 파티클 렌더링
            pixels[i, j] = ti.Vector([0.0, 0.0, 0.0])   #배경을 검은색으로 초기화
                    
        dist_to_sphere = ti.sqrt((sim_i - cx[None]) ** 2 + (sim_j - cy[None]) ** 2) #원의 중심으로부터 거리 측정
        dist_to_sphere_rmb = ti.sqrt((sim_i - rmb_x[None]) ** 2 + (sim_j - rmb_y[None]) ** 2) #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터 거리 측정
        
        if dist_to_sphere <= radius:   #원의 중심으로부터의 거리가 반지름 이하라면
            pixels[i, j] = ti.Vector([0.8, 0.3, 0.3])   #장애물 원을 빨간색으로 렌더링
        if dist_to_sphere_rmb <= rmb_radius[None]:   #마우스 오른쪽 버튼 클릭 시 원의 중심으로부터의 거리가 반지름 이하라면
            pixels[i, j] = ti.Vector([0.3, 0.3, 0.8])   #마우스 오른쪽 버튼 클릭 시 원을 파란색으로 렌더링

#ESC button
def esc_button(gui: ti.GUI, e: ti.GUI.Event):  #ESC 버튼 클릭 시 종료
    if e.key == ti.GUI.ESCAPE:
        gui.running = False

#SPACE button
def space_button(gui: ti.GUI, e: ti.GUI.Event, mode: ti.i32):  #SPACE 버튼 클릭 시 렌더링 모드 변경
    if e.key == ti.GUI.SPACE:
        mode = (mode + 1) % 2   #렌더링 모드 변경 : 0 -> 1 -> 0
    return mode

#LMB button
def lmb_button(gui: ti.GUI):  #LMB 버튼 클릭 시 장애물 이동
    if(gui.is_pressed(ti.GUI.LMB)):
        mouse_x, mouse_y = gui.get_cursor_pos()   #마우스 좌표 가져오기
        cx[None] = (mouse_x * N * 2) % N   #마우스 좌표를 원의 중심 x좌표로 설정
        cy[None] = (mouse_y * N * 2) % N   #마우스 좌표를 원의 중심 y좌표로 설정

#RMB button
def rmb_button(gui: ti.GUI):  #RMB 버튼 클릭 시 임의 장애물 생성
    if(gui.is_pressed(ti.GUI.RMB)):
        mouse_x, mouse_y = gui.get_cursor_pos()   #마우스 좌표 가져오기
        rmb_x[None] = (mouse_x * N * 2) % N   #마우스 좌표를 원의 중심 x좌표로 설정
        rmb_y[None] = (mouse_y * N * 2) % N   #마우스 좌표를 원의 중심 y좌표로 설정
        rmb_radius[None] = radius   #마우스 오른쪽 버튼 클릭 시 원의 반지름
    else:  
        rmb_x[None] = -1000      #마우스 오른쪽 버튼 클릭 시 원의 중심 x좌표 초기화
        rmb_y[None] = -1000      #마우스 오른쪽 버튼 클릭 시 원의 중심 y좌표 초기화
        rmb_radius[None] = 0.0   #마우스 오른쪽 버튼 클릭 시 원의 반지름 초기화
        
#Particle Start
@ti.kernel
def initialize_particle():  #입자 초기 위치 설정
    for i in range(num_particles):
        particles[i] = ti.Vector([ti.random() * N, ti.random() * N])   #입자 위치를 랜덤하게 설정
        
#Particle Advection
@ti.kernel
def particle_advection(u1: ti.template(),dt: ti.f32):  #이류에 따른 파티클 이동
    for i in particles:
        p = particles[i]   #입자 위치 가져오기
        
        speed = bilerp(u1, p)   #입자 위치에서의 속도 벡터값 가져오기
        
        p += speed * dt   #입자 위치 업데이트
        
        if p.x < 0 or p.x >= N or p.y < 0 or p.y >= N:   #입자 위치가 경계를 벗어나면
            p.x = ti.random() * N / 3   #입자 위치를 왼쪽 벽면으로 제한
            p.y = ti.random() * N   #입자 위치를 랜덤하게 설정
            
        particles[i] = p   #입자 위치 업데이트
#endregion


#region : Main Loop
def main():
    #loop에서 전역 변수 사용을 위해 global 선언
    global u0, u1, u_source, s0, s1, s_source, pressure, pressure_jacobi, divergence, pixels, dt, viscosity, diffusion, dissipation, windForce, cx, cy, radius, rmb_x, rmb_y, rmb_radius, velocity_space  
    
    gui = ti.GUI("Karman Vortex Sim - Test", res=(N*2, N*2))

    s0.fill(0)   #배경을 검은색으로 초기화
    s1.fill(0)   #배경을 검은색으로 초기화
    
    sim_time = 0   #sin을 위한 시뮬레이션 시간 초기화
    
    initialize_particle()   #입자 초기 위치 설정

    
    while gui.running:
        for e in gui.get_events(ti.GUI.PRESS):   #GUI 이벤트 처리
            esc_button(gui, e)  #ESC 버튼 클릭 시 종료
            #mode = space_button(gui, e, mode)   #SPACE 버튼 클릭 시 렌더링 모드 변경
            
        lmb_button(gui)   #LMB 버튼 클릭 시 장애물 이동
        rmb_button(gui)   #RMB 버튼 클릭 시 임의 장애물 생성
            
        #boundary에서 addForce 대체
        # addForce(u0, s0, sim_time)   #연기 발생, 모든 grid에서 힘 주입
        sim_time += dt   #시뮬레이션 시간 증가    
         
        # fps 향상을 위해 transport_both 사용 : 속도 벡터장과 연기 벡터장을 동시에 처리
        transport_both(u0, u1, s0, s1, dt)   #속도 벡터장과 연기 벡터장에 대한 advection    
        # transport(u0, u0, u1, dt)   #속도 벡터장에 대한 advection
        # transport(s0, u0, s1, dt)   #연기 벡터장에 대한 advection
        
        particle_advection(u1, dt)   #입자 이동


        #fps 향상을 위해 제외 : 어짜피 viscosity, diffusion 값이 0이므로 Jacobi Iteration 수행해도 변화 없음
        # copy_field(u_source, u1)   #현재 속도 벡터장을 이전 속도 벡터장으로 복사
        # copy_field(s_source, s1)   #현재 연기 벡터장을 이전 연기 벡터장으로 복사
        # diffuse(u1, u0, u_source, viscosity, dt)   #속도 벡터장에 대한 점성
        # diffuse(s1, s0, s_source, diffusion, dt)   #연기 벡터장에 대한 확산
            
        obstacle(u1)    #1차 차단 : 압력 계산 전 유속을 0으로 만들어 장애물 인식
            
        project(u1, pressure, presusre_jacobi, divergence)   #발산 제거
        # dissipate(s1, dissipation, dt)   #연기 감쇠
            
        #fps 향상을 위해 boundary_both 사용 : 속도 벡터장과 연기 벡터장을 동시에 처리
        boundary_both_addForce(u1, s1, sim_time)   #속도 벡터장과 연기 벡터장에 대한 경계 조건 적용
        # boundary_velocity(u1)   #속도 벡터장에 대한 경계 조건 적용
        # boundary_smoke(s1)   #연기 벡터장에 대한 경계 조건 적용
            
        obstacle(u1)   #2차 차단 : 혹시 모를 내부 찌꺼기 제거
            
        u0, u1 = u1, u0   #현재 속도 벡터장을 이전 속도 벡터장으로 복사
        s0, s1 = s1, s0   #현재 연기 벡터장을 이전 연기 벡터장으로 복사
            
        render(velocity_space)    #s1을 픽셀 그리드로 복사
        
        gui.set_image(pixels)   #GUI 창에 픽셀 데이터 젇날
        
        particle_pos = (particles.to_numpy() / float(N)) / 2 + [0.5, 0.0] #입자 위치를 numpy 배열로 변환
        gui.circles(particle_pos, radius=1.5, color=0xFFFFFF)   #입자 위치를 GUI 창에 원으로 표시    
            
        gui.show()  #화면 출력
#endregion

if __name__ == "__main__":
    main()
