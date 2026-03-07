// Import  libraries
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <random>
#include <algorithm>
#include <iomanip>  
#include <mutex>
#include <vector>
#include <filesystem> // Requiere C++17 o superior

#include <fstream>
#include <chrono>
#include <iomanip>
#include <mutex>

#include <Eigen/Dense>
#include <Eigen/Geometry>  
#include <onnxruntime_cxx_api.h>

#include <franka/duration.h>
#include <franka/exception.h>
#include <franka/model.h>
#include <franka/robot.h>
#include <franka/gripper.h>
#include "examples_common.h"

Eigen::Quaterniond eulerToQuaternion(double roll, double pitch, double yaw) {
    // Convertir grados a radianes
    double r = roll * M_PI / 180.0;
    double p = pitch * M_PI / 180.0;
    double y = yaw * M_PI / 180.0;

    // Crear cuaternión a partir de ángulos de Euler (convención ZYX)
    Eigen::AngleAxisd rollAngle(r, Eigen::Vector3d::UnitX());
    Eigen::AngleAxisd pitchAngle(p, Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd yawAngle(y, Eigen::Vector3d::UnitZ());

    Eigen::Quaterniond q = yawAngle * pitchAngle * rollAngle;
    return q.normalized();
}
// Convert quaternion to euler
Eigen::Vector3d quaternionToEuler(const Eigen::Quaterniond& quat) {
    // Convertir el cuaternión a matriz de rotación
    Eigen::Matrix3d R = quat.toRotationMatrix();

    // Calcular los ángulos de Euler en el orden ZYX (Yaw, Pitch, Roll)
    double yaw = atan2(R(1, 0), R(0, 0)); // Yaw (Z)
    double pitch = atan2(-R(2, 0), sqrt(R(2, 1) * R(2, 1) + R(2, 2) * R(2, 2))); // Pitch (Y)
    double roll = atan2(R(2, 1), R(2, 2)); // Roll (X)

    // Convertir de radianes a grados
    yaw = yaw * 180.0 / M_PI;
    pitch = pitch * 180.0 / M_PI;
    roll = roll * 180.0 / M_PI;

    // Retornar los ángulos de Euler en grados
    return Eigen::Vector3d(yaw, pitch, roll);
}
    
// Generic function for control one arm (for threads)
void controlRobot(franka::Robot& robot, const std::function<franka::Torques(const franka::RobotState&, franka::Duration)>& callback) {
    try {
        robot.control(callback);
    } catch (const franka::Exception& e) {
        std::cerr << "Error al controlar el robot: " << e.what() << std::endl;
    }
}

// For path_planning positiion between 2 points with N samples
std::vector<Eigen::Vector3d> generarPath(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, int numMuestras) {
    std::vector<Eigen::Vector3d> path;
    path.reserve(numMuestras); // Reservar espacio para evitar realocaciones

    for (int i = 0; i < numMuestras; ++i) {
        double t = static_cast<double>(i) / (numMuestras - 1); // Calcular el factor t
        Eigen::Vector3d punto = p0 + t * (p1 - p0); // Interpolar
        path.push_back(punto); // Añadir el punto al path
    }

    return path;
}
  
// For path planning quaternions usin slerp
std::vector<Eigen::Quaterniond> generarPathQuaternions(const Eigen::Quaterniond& q0, const Eigen::Quaterniond& q1, int numMuestras) {
    std::vector<Eigen::Quaterniond> path;
    path.reserve(numMuestras); // Reservar espacio para evitar realocaciones

    for (int i = 0; i < numMuestras; ++i) {
        double t = static_cast<double>(i) / (numMuestras - 1); // Factor de interpolación
        Eigen::Quaterniond qInterpolado = q0.slerp(t, q1); // Interpolación Slerp
        path.push_back(qInterpolado); // Añadir el cuaternión interpolado al path
    }

    return path;
}

// Function for generate random data (for evaluate sintaxis in the loop control)
std::vector<float> generate_random_data(const std::vector<int64_t>& shape) {
    size_t total_elements = 1;
    for (auto dim : shape) {
        total_elements *= static_cast<size_t>(dim > 0 ? dim : 1);
    }
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    std::vector<float> data(total_elements);
    std::generate(data.begin(), data.end(), [&](){ return dist(gen); });
    return data;
}

std::vector<float> desnormalizar_acciones(
    const float* acciones_normalizadas,  // puntero al array normalizado
    size_t size,                         // cantidad de elementos
    const std::vector<float>& action_low,
    const std::vector<float>& action_high)
{
    // if (size != action_low.size() || size != action_high.size()) {
    //     throw std::invalid_argument("Tamaño de límites no coincide con el tamaño de las acciones.");
    // }

    if (size != action_low.size() || size != action_high.size()) {
        std::cerr << "Error: Tamaños incompatibles\n";
        std::cerr << " - acciones_normalizadas size: " << size << "\n";
        std::cerr << " - action_low size: " << action_low.size() << "\n";
        std::cerr << " - action_high size: " << action_high.size() << "\n";
        throw std::invalid_argument("Tamaño de límites no coincide con el tamaño de las acciones.");
    }

    std::vector<float> acciones_reales;
    acciones_reales.reserve(size);

    for (size_t i = 0; i < size; ++i) {
        float real = 0.5f * (acciones_normalizadas[i] + 1.0f) *
                     (action_high[i] - action_low[i]) + action_low[i];
        acciones_reales.push_back(real);
    }

    return acciones_reales;
}

// Función auxiliar para imprimir vectores con 3 decimales
auto print_vector = [](const std::string& name, const std::vector<float>& vec, int start, int size) {
    std::cout << name << ": [";
    std::cout << std::fixed << std::setprecision(3);  // 3 decimales fijos
    for (int i = start; i < start + size; ++i) {
        std::cout << vec[i];
        if (i < start + size - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
};

void print_input_data(const std::vector<float>& input_data) {
    // Función auxiliar para imprimir vectores
    auto print_vector = [](const std::string& name, 
                          const std::vector<float>& data, 
                          size_t start, 
                          size_t count) {
        std::cout << name << ": [";
        for(size_t i = 0; i < count; ++i) {
            std::cout << std::fixed << std::setprecision(3) << data[start + i];
            if(i < count - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    };

    // 1. q_sin (7 elementos)
    print_vector("q_sin", input_data, 0, 7);

    // 2. q_cos (7 elementos)
    print_vector("q_cos", input_data, 7, 7);

    // 3. q (7 elementos)
    print_vector("q", input_data, 14, 7);

    // 4. dq (7 elementos)
    print_vector("dq", input_data, 21, 7);

    // 5. tau_task (7 elementos)
    print_vector("tau_task", input_data, 28, 7);

    // 6. xpos_d (3 elementos)
    print_vector("xpos_d", input_data, 35, 3);

    // 7. xquat_d (4 elementos)
    std::cout << "xquat_d: [w=" << std::fixed << std::setprecision(3) << input_data[38] 
            << ", x=" << input_data[39] 
            << ", y=" << input_data[40] 
            << ", z=" << input_data[41] << "]" << std::endl;

    // 8. position (3 elementos)
    print_vector("position", input_data, 42, 3);

    // 9. orientation (4 elementos)
    std::cout << "orientation: [w=" << std::fixed << std::setprecision(3) << input_data[45] 
            << ", x=" << input_data[46] 
            << ", y=" << input_data[47] 
            << ", z=" << input_data[48] << "]" << std::endl;

    // 10. error_xpos (3 elementos)
    print_vector("error_xpos", input_data, 49, 3);

    // 11. error_xquat (4 elementos)
    std::cout << "error_xquat: [w=" << std::fixed << std::setprecision(3) << input_data[52] 
            << ", x=" << input_data[53] 
            << ", y=" << input_data[54] 
            << ", z=" << input_data[55] << "]" << std::endl;

    std::cout << "--------------------------------------------------\n" << std::endl;
}

void print_policy_output(std::vector<Ort::Value>& output_tensors, 
                        const std::string& unit) 
{
    // Verificar que hay outputs
    if(output_tensors.empty()) {
        std::cerr << "Error: No output tensors to print" << std::endl;
        return;
    }

    // Obtener el primer tensor de salida
    const auto& output_tensor = output_tensors.front();
    
    // Extraer datos y forma del tensor
    const float* output_data = output_tensor.GetTensorData<float>();

    auto tensor_shape = output_tensor.GetTensorTypeAndShapeInfo().GetShape();
    
    // Calcular número de elementos (asumiendo forma [1, N])
    size_t num_output_elements = tensor_shape.empty() ? 0 : tensor_shape[1];

    // Crear vector de salida
    std::vector<float> output_vector(output_data, output_data + num_output_elements);

    // Configurar formato de impresión
    std::cout << "\n[Policy Output]" << std::endl;
    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << std::fixed << std::setprecision(3);

    // Imprimir cada valor
    for(size_t i = 0; i < output_vector.size(); ++i) {
        std::cout << "Joint " << i + 1 << ": " << output_vector[i] << " " << unit << std::endl;
    }

    std::cout << "--------------------------------------------------\n" << std::endl;
}

void print_desnormalized_actions(const std::vector<float>& acciones_reales, 
                                const std::string& unit) 
{
    std::cout << "\n[Acciones Desnormalizadas]" << std::endl;
    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << std::fixed << std::setprecision(3);

    for(size_t i = 0; i < acciones_reales.size(); ++i) {
        std::cout << "Joint " << i + 1 << ": " << acciones_reales[i] << " " << unit << std::endl;
    }

    std::cout << "--------------------------------------------------\n" << std::endl;
}

// Esta función construye los vectores low y high concatenando en orden los elementos dados
void build_composed_action_limits(
    const std::vector<float>& force_low,
    const std::vector<float>& force_high,
    const std::vector<float>& tau_low,
    const std::vector<float>& tau_high,
    std::vector<float>& low_out,
    std::vector<float>& high_out)
{
    low_out.clear();
    high_out.clear();

    // Concatenar dos veces [force_low, tau_low]
    for (int i = 0; i < 2; ++i) {
        low_out.insert(low_out.end(), force_low.begin(), force_low.end());
        low_out.insert(low_out.end(), tau_low.begin(), tau_low.end());

        high_out.insert(high_out.end(), force_high.begin(), force_high.end());
        high_out.insert(high_out.end(), tau_high.begin(), tau_high.end());
    }
}

// Classes Blocks
class OnnxModelInterface {
    private:
        Ort::Env env;
        Ort::Session session;
        Ort::MemoryInfo memory_info;
        Ort::AllocatorWithDefaultOptions allocator;
        
        std::vector<const char*> input_names;
        std::vector<std::vector<int64_t>> input_shapes;
        std::vector<Ort::AllocatedStringPtr> input_names_holder;
        size_t num_inputs;
        
        std::vector<const char*> output_names;
        std::vector<std::vector<int64_t>> output_shapes;
        std::vector<Ort::AllocatedStringPtr> output_names_holder;
        size_t num_outputs;
    
    public:
        // Constructor
        OnnxModelInterface(const char* model_path) 
            : env(ORT_LOGGING_LEVEL_WARNING, "InferenceApp"),
              session(env, model_path, Ort::SessionOptions{}),
              memory_info(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU))
        {
            // Configurar opciones de sesión
            Ort::SessionOptions session_options;
            session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            session_options.SetIntraOpNumThreads(1);
            
            // Recrear la sesión con las opciones configuradas
            session = Ort::Session(env, model_path, session_options);
    
            // Procesar entradas
            num_inputs = session.GetInputCount();
            input_names.resize(num_inputs);
            input_shapes.resize(num_inputs);
    
            std::cout << "=== Entradas del modelo ===\n";
            for(size_t i = 0; i < num_inputs; ++i) {
                auto name_ptr = session.GetInputNameAllocated(i, allocator);
                input_names_holder.push_back(std::move(name_ptr));
                input_names[i] = input_names_holder.back().get();
                
                auto type_info = session.GetInputTypeInfo(i);
                auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
                auto shape = tensor_info.GetShape();
                
                // Manejar dimensiones dinámicas
                for(auto& dim : shape) {
                    dim = dim == -1 ? 1 : dim;
                }
                input_shapes[i] = shape;
    
                std::cout << "Entrada " << i << ":\n"
                          << "  Nombre: " << input_names[i] << "\n"
                          << "  Forma: [ ";
                for(auto d : shape) std::cout << d << " ";
                std::cout << "]\n\n";
            }
    
            // Procesar salidas
            num_outputs = session.GetOutputCount();
            output_names.resize(num_outputs);
            output_shapes.resize(num_outputs);
    
            std::cout << "=== Salidas del modelo ===\n";
            for(size_t i = 0; i < num_outputs; ++i) {
                auto name_ptr = session.GetOutputNameAllocated(i, allocator);
                output_names_holder.push_back(std::move(name_ptr));
                output_names[i] = output_names_holder.back().get();
                
                auto type_info = session.GetOutputTypeInfo(i);
                auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
                output_shapes[i] = tensor_info.GetShape();
    
                std::cout << "Salida " << i << ":\n"
                          << "  Nombre: " << output_names[i] << "\n"
                          << "  Forma: [ ";
                for(auto d : output_shapes[i]) std::cout << d << " ";
                std::cout << "]\n\n";
            }
        }
    
        // Destructor
        ~OnnxModelInterface() {
            // Liberar recursos en orden inverso
            output_names_holder.clear();
            input_names_holder.clear();
        }
    
        // Obtener información de las entradas
        const std::vector<const char*>& get_input_names() const { return input_names; }
        const std::vector<std::vector<int64_t>>& get_input_shapes() const { return input_shapes; }
    
        // Obtener información de las salidas
        const std::vector<const char*>& get_output_names() const { return output_names; }
        const std::vector<std::vector<int64_t>>& get_output_shapes() const { return output_shapes; }
    
        // Obtener memoria info
        const Ort::MemoryInfo& get_memory_info() const { return memory_info; }
        
        // Obtener sesión
        Ort::Session& get_session() { return session; }
    
        // Obtener número de entradas
        size_t get_num_inputs() const { return num_inputs; }
    
        // Obtener número de salidas
        size_t get_num_outputs() const { return num_outputs; }
    };
  
struct SharedObservation {
    // Mutexes separados para cada sección
    std::mutex left_mtx;
    std::mutex right_mtx;
    std::mutex melon_mtx;
    
    // Datos del brazo izquierdo
    Eigen::Vector3d xpos_l;
    Eigen::Vector3d xpos_d_l;
    Eigen::Vector3d pos_diff_l;
    Eigen::Quaterniond xquat_l;
    Eigen::Quaterniond xquat_d_l;
    Eigen::Matrix<double, 6, 1> xvel_l;
    Eigen::Matrix<double, 6, 1> force_ext_ee_l;
    Eigen::VectorXd left_compensation_ant;

    // Datos del brazo derecho
    Eigen::Vector3d xpos_r;
    Eigen::Vector3d xpos_d_r;
    Eigen::Vector3d pos_diff_r;
    Eigen::Quaterniond xquat_r;
    Eigen::Quaterniond xquat_d_r;
    Eigen::Matrix<double, 6, 1> xvel_r;
    Eigen::Matrix<double, 6, 1> force_ext_ee_r;
    Eigen::VectorXd right_compensation_ant;

    // Datos del melón
    Eigen::Vector3d xpos_melon;
    Eigen::Vector3d xpos_melon_d;
    Eigen::Vector3d xpos_melon_error;

    // Métodos de actualización para el brazo izquierdo (usados en su thread)
    void update_left(
        const Eigen::Vector3d& new_xpos_l,
        const Eigen::Vector3d& new_xpos_d_l,
        const Eigen::Quaterniond& new_xquat_l,
        const Eigen::Quaterniond& new_xquat_d_l,
        const Eigen::Matrix<double, 6, 1>& new_xvel_l,
        const Eigen::Matrix<double, 6, 1>& new_force_ext_ee_l,
        const Eigen::VectorXd& new_left_compensation_ant
    ) {
        std::lock_guard<std::mutex> lock(left_mtx);
        xpos_l = new_xpos_l;
        xpos_d_l = new_xpos_d_l;
        pos_diff_l = new_xpos_d_l - new_xpos_l;
        xquat_l = new_xquat_l;
        xquat_d_l = new_xquat_d_l;
        xvel_l = new_xvel_l;
        force_ext_ee_l = new_force_ext_ee_l;
        left_compensation_ant = new_left_compensation_ant;
    }

    // Métodos de actualización para el brazo derecho (usados en su thread)
    void update_right(
        const Eigen::Vector3d& new_xpos_r,
        const Eigen::Vector3d& new_xpos_d_r,
        const Eigen::Quaterniond& new_xquat_r,
        const Eigen::Quaterniond& new_xquat_d_r,
        const Eigen::Matrix<double, 6, 1>& new_xvel_r,
        const Eigen::Matrix<double, 6, 1>& new_force_ext_ee_r,
        const Eigen::VectorXd& new_right_compensation_ant
    ) {
        std::lock_guard<std::mutex> lock(right_mtx);
        xpos_r = new_xpos_r;
        xpos_d_r = new_xpos_d_r;
        pos_diff_r = new_xpos_d_r - new_xpos_r;
        xquat_r = new_xquat_r;
        xquat_d_r = new_xquat_d_r;
        xvel_r = new_xvel_r;
        force_ext_ee_r = new_force_ext_ee_r;
        right_compensation_ant = new_right_compensation_ant;
    }

    // Método para actualizar el melón (puede ser llamado desde ambos threads)
    void update_melon(
        const Eigen::Vector3d& new_xpos_melon,
        const Eigen::Vector3d& new_xpos_melon_d
    ) {
        std::lock_guard<std::mutex> lock(melon_mtx);
        xpos_melon = new_xpos_melon;
        xpos_melon_d = new_xpos_melon_d;
        xpos_melon_error = new_xpos_melon_d - new_xpos_melon;
    }

    // Método para obtener todos los datos como un vector de floats (para RL)
    std::vector<float> get_full_observation() {
        // Bloquear todos los mutexes de forma segura
        std::unique_lock<std::mutex> lock1(left_mtx, std::defer_lock);
        std::unique_lock<std::mutex> lock2(right_mtx, std::defer_lock);
        std::unique_lock<std::mutex> lock3(melon_mtx, std::defer_lock);
        std::lock(lock1, lock2, lock3);
        
        std::vector<float> full_obs;
        full_obs.reserve(81);
        
        // Función lambda para agregar datos de vectores Eigen
        auto append_eigen = [&](const auto& vec) {
            for (int i = 0; i < vec.size(); ++i) {
                full_obs.push_back(static_cast<float>(vec[i]));
            }
        };
        
        // Función lambda para agregar cuaterniones
        auto append_quat = [&](const Eigen::Quaterniond& q) {
            full_obs.push_back(static_cast<float>(q.x()));
            full_obs.push_back(static_cast<float>(q.y()));
            full_obs.push_back(static_cast<float>(q.z()));
            full_obs.push_back(static_cast<float>(q.w()));
        };
        
        // Agregar datos del brazo izquierdo
        append_eigen(xpos_l);
        append_eigen(xpos_d_l);
        append_eigen(pos_diff_l);
        append_quat(xquat_l);
        append_quat(xquat_d_l);
        append_eigen(xvel_l);
        append_eigen(force_ext_ee_l);
        append_eigen(left_compensation_ant);
        
        // Agregar datos del brazo derecho
        append_eigen(xpos_r);
        append_eigen(xpos_d_r);
        append_eigen(pos_diff_r);
        append_quat(xquat_r);
        append_quat(xquat_d_r);
        append_eigen(xvel_r);
        append_eigen(force_ext_ee_r);
        append_eigen(right_compensation_ant);
        
        // Agregar datos del melón
        append_eigen(xpos_melon);
        append_eigen(xpos_melon_d);
        append_eigen(xpos_melon_error);
        
        return full_obs;
    }
};

void printObservation(const std::vector<float>& obs) {
    // Configuración de formato
    const int col_width = 15;
    const int section_width = col_width * 3;
    const std::string separator = std::string(section_width, '-');
    
    // Colores ANSI
    const std::string reset = "\033[0m";
    const std::string bold = "\033[1m";
    const std::string red = "\033[31m";
    const std::string green = "\033[32m";
    const std::string blue = "\033[34m";
    const std::string cyan = "\033[36m";
    const std::string magenta = "\033[35m";
    const std::string yellow = "\033[33m";

    // Función para imprimir sección
    auto print_section = [&](const std::string& title, 
                            const std::vector<std::string>& labels, 
                            const std::vector<float>& values,
                            const std::string& color) {
        std::cout << "\n" << bold << color << title << reset << "\n";
        std::cout << color << separator << reset << "\n";
        
        for (size_t i = 0; i < labels.size(); ++i) {
            std::cout << std::left << std::setw(col_width) 
                      << color + labels[i] + reset
                      << std::fixed << std::setprecision(6)
                      << std::setw(col_width) << values[i];
            
            // Nueva línea cada 3 elementos
            if ((i + 1) % 3 == 0) std::cout << "\n";
        }
        std::cout << "\n";
    };

    // Extraer datos de la observación
    // Asumiendo tamaños fijos basados en tu estructura
    std::vector<float> left_data(obs.begin(), obs.begin() + 36);
    std::vector<float> right_data(obs.begin() + 36, obs.begin() + 72);
    std::vector<float> melon_data(obs.begin() + 72, obs.end());

    // Imprimir encabezado
    std::cout << "\n\n";
    std::cout << bold << blue 
              << " FULL OBSERVATION STATE (size: " << obs.size() << ")\n"
              << "\n";

    // Brazo izquierdo
    print_section(" LEFT ARM ", {
        "xpos_x", "xpos_y", "xpos_z",
        "xdes_x", "xdes_y", "xdes_z",
        "diff_x", "diff_y", "diff_z",
        "quat_x", "quat_y", "quat_z", "quat_w",
        "qdes_x", "qdes_y", "qdes_z", "qdes_w",
        "vel_1", "vel_2", "vel_3", "vel_4", "vel_5", "vel_6",
        "force_1", "force_2", "force_3", "force_4", "force_5", "force_6",
        "comp_1", "comp_2", "comp_3", "comp_4", "comp_5", "comp_6", "comp_7"
    }, left_data, green);

    // Brazo derecho
    print_section(" RIGHT ARM ", {
        "xpos_x", "xpos_y", "xpos_z",
        "xdes_x", "xdes_y", "xdes_z",
        "diff_x", "diff_y", "diff_z",
        "quat_x", "quat_y", "quat_z", "quat_w",
        "qdes_x", "qdes_y", "qdes_z", "qdes_w",
        "vel_1", "vel_2", "vel_3", "vel_4", "vel_5", "vel_6",
        "force_1", "force_2", "force_3", "force_4", "force_5", "force_6",
        "comp_1", "comp_2", "comp_3", "comp_4", "comp_5", "comp_6", "comp_7"
    }, right_data, yellow);

    // Melón
    print_section(" WATERMELON ", {
        "pos_x", "pos_y", "pos_z",
        "des_x", "des_y", "des_z",
        "err_x", "err_y", "err_z"
    }, melon_data, magenta);

    // Pie de página
    std::cout << bold << blue 
              << "\n" << separator << "\n"
              << " END OF OBSERVATION " << reset
              << "\n\n";
};

// class DataLogger {
// public:
//     DataLogger(const std::string& arm_prefix, int num_joints) 
//         : num_joints(num_joints) {
//         filename = arm_prefix + "_data.csv";
//         initializeFile();
//     }

//     void logData(const Eigen::Vector3d& xpos_melon,
//                  const Eigen::Vector3d& xpos_melon_d,
//                  const Eigen::VectorXd& tau_ic,
//                  const Eigen::VectorXd& tau_rl,
//                  const Eigen::VectorXd& tau_smooth) {
//         // Verificar tamaños de los vectores
//         assert(tau_ic.size() == num_joints);
//         assert(tau_rl.size() == num_joints);
//         assert(tau_smooth.size() == num_joints);

//         std::lock_guard<std::mutex> lock(file_mutex);
//         std::ofstream file(filename, std::ios::app);
        
//         if (file.is_open()) {
//             // Obtener timestamp con microsegundos
//             auto now = std::chrono::system_clock::now();
//             auto epoch = now.time_since_epoch();
//             auto sec = std::chrono::duration_cast<std::chrono::seconds>(epoch);
//             auto mic = std::chrono::duration_cast<std::chrono::microseconds>(epoch - sec);
            
//             file << sec.count() << "." 
//                  << std::setfill('0') << std::setw(6) << mic.count() << ",";
            
//             // Escribir vectores de posición (siempre 3 elementos)
//             file << xpos_melon[0] << "," << xpos_melon[1] << "," << xpos_melon[2] << ","
//                  << xpos_melon_d[0] << "," << xpos_melon_d[1] << "," << xpos_melon_d[2] << ",";
            
//             // Escribir todos los torques con separadores correctos
//             for (int i = 0; i < num_joints; ++i) 
//                 file << tau_ic[i] << ",";
//             for (int i = 0; i < num_joints; ++i) 
//                 file << tau_rl[i] << ",";
//             for (int i = 0; i < num_joints - 1; ++i) 
//                 file << tau_smooth[i] << ",";
//             file << tau_smooth[num_joints - 1] << "\n";
//         }
//     }

// private:
//     void initializeFile() {
//         std::ofstream file(filename);
//         if (file.is_open()) {
//             file << "timestamp,"
//                  << "xpos_melon_x,xpos_melon_y,xpos_melon_z,"
//                  << "xpos_melon_d_x,xpos_melon_d_y,xpos_melon_d_z,";
            
//             // Generar encabezado dinámico basado en num_joints
//             for (int i = 1; i <= num_joints; ++i)
//                 file << "tau_d_" << i << ",";
//             for (int i = 1; i <= num_joints; ++i)
//                 file << "tau_final_" << i << ",";
//             for (int i = 1; i <= num_joints; ++i) {
//                 file << "dq_" << i;
//                 if (i < num_joints) file << ",";
//             }
//             file << "\n";
//         }
//     }

//     std::string filename;
//     std::mutex file_mutex;
//     int num_joints;
// };

class DataLogger {
public:
    DataLogger(const std::string& arm_prefix, int num_joints) 
        : num_joints(num_joints) {
        filename = arm_prefix + "_data.csv";
        initializeFile();
    }

    void logData(const Eigen::Vector3d& xpos_melon,
                 const Eigen::Vector3d& xpos_melon_d,
                 const Eigen::VectorXd& tau_ic,
                 const Eigen::VectorXd& tau_rl,
                 const Eigen::VectorXd& tau_smooth,
                 // Nuevas variables para brazo derecho:
                 const Eigen::VectorXd& tau_d_r,
                 const Eigen::VectorXd& tau_final_r,
                 const Eigen::VectorXd& dq_r) 
    {
        assert(tau_ic.size() == num_joints);
        assert(tau_rl.size() == num_joints);
        assert(tau_smooth.size() == num_joints);
        // Validar tamaños nuevo brazo derecho
        assert(tau_d_r.size() == num_joints);
        assert(tau_final_r.size() == num_joints);
        assert(dq_r.size() == num_joints);

        std::lock_guard<std::mutex> lock(file_mutex);
        std::ofstream file(filename, std::ios::app);
        
        if (file.is_open()) {
            auto now = std::chrono::system_clock::now();
            auto epoch = now.time_since_epoch();
            auto sec = std::chrono::duration_cast<std::chrono::seconds>(epoch);
            auto mic = std::chrono::duration_cast<std::chrono::microseconds>(epoch - sec);
            
            file << sec.count() << "." 
                 << std::setfill('0') << std::setw(6) << mic.count() << ",";
            
            file << xpos_melon[0] << "," << xpos_melon[1] << "," << xpos_melon[2] << ","
                 << xpos_melon_d[0] << "," << xpos_melon_d[1] << "," << xpos_melon_d[2] << ",";
            
            for (int i = 0; i < num_joints; ++i) file << tau_ic[i] << ",";
            for (int i = 0; i < num_joints; ++i) file << tau_rl[i] << ",";
            for (int i = 0; i < num_joints - 1; ++i) file << tau_smooth[i] << ",";
            file << tau_smooth[num_joints - 1] << ",";

            // Agregar datos brazo derecho: tau_d_r, tau_final_r, dq_r
            for (int i = 0; i < num_joints; ++i) file << tau_d_r[i] << ",";
            for (int i = 0; i < num_joints; ++i) file << tau_final_r[i] << ",";
            for (int i = 0; i < num_joints - 1; ++i) file << dq_r[i] << ",";
            file << dq_r[num_joints - 1] << "\n";
        }
    }

private:
    void initializeFile() {
        std::ofstream file(filename);
        if (file.is_open()) {
            file << "timestamp,"
                 << "xpos_melon_x,xpos_melon_y,xpos_melon_z,"
                 << "xpos_melon_d_x,xpos_melon_d_y,xpos_melon_d_z,";
            
            // tau brazo izquierdo
            for (int i = 1; i <= num_joints; ++i)
                file << "tau_d_l" << i << ",";
            for (int i = 1; i <= num_joints; ++i)
                file << "tau_final_l" << i << ",";
            for (int i = 1; i <= num_joints; ++i) {
                file << "dq_l" << i << ",";
            }

            // tau brazo derecho - agregar encabezados nuevos
            for (int i = 1; i <= num_joints; ++i)
                file << "tau_d_r" << i << ",";
            for (int i = 1; i <= num_joints; ++i)
                file << "tau_final_r" << i << ",";
            for (int i = 1; i <= num_joints; ++i) {
                file << "dq_r" << i;
                if (i < num_joints) file << ",";
            }

            file << "\n";
        }
    }

    std::string filename;
    std::mutex file_mutex;
    int num_joints;
};

// Estructuras para quaternions y dual quaternions
struct Quat {
    double w, x, y, z;
    
    Quat operator*(const Quat& q) const {
        return {
            w*q.w - x*q.x - y*q.y - z*q.z,
            w*q.x + x*q.w + y*q.z - z*q.y,
            w*q.y - x*q.z + y*q.w + z*q.x,
            w*q.z + x*q.y - y*q.x + z*q.w
        };
    }
    
    Quat operator*(double scalar) const {
        return { w*scalar, x*scalar, y*scalar, z*scalar };
    }
    
    Quat operator+(const Quat& q) const {
        return { w+q.w, x+q.x, y+q.y, z+q.z };
    }
    
    Quat operator-(const Quat& q) const {
        return { w - q.w, x - q.x, y - q.y, z - q.z };
    }
    
    Quat conjugate() const {
        return { w, -x, -y, -z };
    }
};

struct DualQuat {
    Quat real;
    Quat dual;
    
    DualQuat operator*(double scalar) const {
        return { real * scalar, dual * scalar };
    }
    
    DualQuat operator+(const DualQuat& dq) const {
        return { real + dq.real, dual + dq.dual };
    }
};

// Funciones auxiliares
double dot(const Quat& a, const Quat& b) {
    return a.w*b.w + a.x*b.x + a.y*b.y + a.z*b.z;
}

DualQuat normalize(const DualQuat& dq) {
    double normReal = std::sqrt(dot(dq.real, dq.real));
    if (normReal < 1e-8) return dq;
    
    Quat realNorm = dq.real * (1.0 / normReal);
    double dotProduct = dot(realNorm, dq.dual);
    Quat dualNorm = (dq.dual - realNorm * dotProduct) * (1.0 / normReal);
    
    return { realNorm, dualNorm };
}

// Interpolación ScLERP
DualQuat ScLERP(const DualQuat& dq0, const DualQuat& dq1, double t) {
    DualQuat dq0_norm = normalize(dq0);
    DualQuat dq1_norm = normalize(dq1);
    
    double dotReal = dot(dq0_norm.real, dq1_norm.real);
    
    DualQuat dq1_corrected = dq1_norm;
    if (dotReal < 0.0) {
        dq1_corrected.real = dq1_norm.real * -1.0;
        dq1_corrected.dual = dq1_norm.dual * -1.0;
        dotReal = -dotReal;
    }
    
    dotReal = std::clamp(dotReal, -1.0, 1.0);
    double theta = std::acos(dotReal);
    
    double sinTheta = std::sin(theta);
    double coeff0, coeff1;
    
    if (sinTheta < 1e-6) {
        coeff0 = 1.0 - t;
        coeff1 = t;
    } else {
        coeff0 = std::sin((1.0 - t) * theta) / sinTheta;
        coeff1 = std::sin(t * theta) / sinTheta;
    }
    
    DualQuat result = dq0_norm * coeff0 + dq1_corrected * coeff1;
    return normalize(result);
}

// Conversión entre Eigen y DualQuat
DualQuat fromEigen(const Eigen::Vector3d& translation, 
                   const Eigen::Quaterniond& rotation) {
    Eigen::Quaterniond rot_norm = rotation.normalized();
    
    Quat real;
    real.w = rot_norm.w();
    real.x = rot_norm.x();
    real.y = rot_norm.y();
    real.z = rot_norm.z();
    
    Quat t_quat{0.0, translation.x(), translation.y(), translation.z()};
    Quat dual = (t_quat * real) * 0.5;
    
    return {real, dual};
}

std::pair<Eigen::Vector3d, Eigen::Quaterniond> toEigen(const DualQuat& dq) {
    Eigen::Quaterniond rotation(dq.real.w, dq.real.x, dq.real.y, dq.real.z);
    rotation.normalize();
    
    Quat real_conj = dq.real.conjugate();
    Quat t_quat = (dq.dual * real_conj) * 2.0;
    
    Eigen::Vector3d translation(t_quat.x, t_quat.y, t_quat.z);
    return {translation, rotation};
}

// // Alias para simplificar
// using TrayectoriaBrazo = std::pair<std::vector<Eigen::Vector3d>, std::vector<Eigen::Quaterniond>>;

// // Función para generar trayectoria de un solo brazo
// TrayectoriaBrazo generarTrayectoriaBrazo(
//     const std::vector<Eigen::Vector3d>& waypoints_pos,
//     const std::vector<Eigen::Quaterniond>& waypoints_quat,
//     int num_muestras)
// {
//     // Validación
//     if (waypoints_pos.size() != waypoints_quat.size() || waypoints_pos.size() < 2) {
//         throw std::invalid_argument("Número inválido de waypoints");
//     }

//     // Lambda para generar segmentos con ScLERP
//     auto generarSegmentoScLERP = [](const Eigen::Vector3d& start_pos, const Eigen::Quaterniond& start_rot,
//                                     const Eigen::Vector3d& end_pos, const Eigen::Quaterniond& end_rot,
//                                     int num_samples) 
//         -> TrayectoriaBrazo 
//     {
//         std::vector<Eigen::Vector3d> segment_pos;
//         std::vector<Eigen::Quaterniond> segment_quat;
        
//         DualQuat dq_start = fromEigen(start_pos, start_rot);
//         DualQuat dq_end = fromEigen(end_pos, end_rot);
        
//         for (int i = 0; i < num_samples; ++i) {
//             double t = static_cast<double>(i) / (num_samples - 1);
//             DualQuat dq_interp = ScLERP(dq_start, dq_end, t);
//             auto [pos, quat] = toEigen(dq_interp);
//             segment_pos.push_back(pos);
//             segment_quat.push_back(quat);
//         }
        
//         return {segment_pos, segment_quat};
//     };

//     // Vectores de trayectoria completa
//     std::vector<Eigen::Vector3d> path_pos;
//     std::vector<Eigen::Quaterniond> path_quat;

//     // Generar segmentos entre waypoints consecutivos
//     for (size_t i = 0; i < waypoints_pos.size() - 1; ++i) {
//         auto [seg_pos, seg_quat] = generarSegmentoScLERP(
//             waypoints_pos[i], waypoints_quat[i],
//             waypoints_pos[i+1], waypoints_quat[i+1],
//             num_muestras
//         );
        
//         // Concatenar segmento
//         path_pos.insert(path_pos.end(), seg_pos.begin(), seg_pos.end());
//         path_quat.insert(path_quat.end(), seg_quat.begin(), seg_quat.end());
//     }

//     return {path_pos, path_quat};
// }

// // Función principal para ambos brazos
// std::pair<TrayectoriaBrazo, TrayectoriaBrazo> generarTrayectoriaCompleta(
//     const std::vector<Eigen::Vector3d>& waypoints_pos_l,
//     const std::vector<Eigen::Quaterniond>& waypoints_quat_l,
//     const std::vector<Eigen::Vector3d>& waypoints_pos_r,
//     const std::vector<Eigen::Quaterniond>& waypoints_quat_r,
//     int num_muestras)
// {
//     TrayectoriaBrazo izquierda = generarTrayectoriaBrazo(waypoints_pos_l, waypoints_quat_l, num_muestras);
//     TrayectoriaBrazo derecha = generarTrayectoriaBrazo(waypoints_pos_r, waypoints_quat_r, num_muestras);
    
//     return {izquierda, derecha};
// }










// Alias para simplificar
using TrayectoriaBrazo = std::pair<std::vector<Eigen::Vector3d>, std::vector<Eigen::Quaterniond>>;

// Función para generar segmento con ScLERP
TrayectoriaBrazo generarSegmentoScLERP(
    const Eigen::Vector3d& start_pos, 
    const Eigen::Quaterniond& start_rot,
    const Eigen::Vector3d& end_pos, 
    const Eigen::Quaterniond& end_rot,
    int num_samples) 
{
    std::vector<Eigen::Vector3d> segment_pos;
    std::vector<Eigen::Quaterniond> segment_quat;
    
    DualQuat dq_start = fromEigen(start_pos, start_rot);
    DualQuat dq_end = fromEigen(end_pos, end_rot);
    
    for (int i = 0; i < num_samples; ++i) {
        double t = static_cast<double>(i) / (num_samples - 1);
        DualQuat dq_interp = ScLERP(dq_start, dq_end, t);
        auto [pos, quat] = toEigen(dq_interp);
        segment_pos.push_back(pos);
        segment_quat.push_back(quat);
    }
    
    return {segment_pos, segment_quat};
}

// Función para generar trayectoria de un solo brazo con muestras por segmento
TrayectoriaBrazo generarTrayectoriaBrazo(
    const std::vector<Eigen::Vector3d>& waypoints_pos,
    const std::vector<Eigen::Quaterniond>& waypoints_quat,
    const std::vector<int>& num_muestras_por_segmento)  // Cambio clave: vector de muestras por segmento
{
    // Validación
    if (waypoints_pos.size() != waypoints_quat.size() || waypoints_pos.size() < 2) {
        throw std::invalid_argument("Número inválido de waypoints");
    }
    if (waypoints_pos.size() - 1 != num_muestras_por_segmento.size()) {
        throw std::invalid_argument("Número de segmentos no coincide con muestras especificadas");
    }

    std::vector<Eigen::Vector3d> path_pos;
    std::vector<Eigen::Quaterniond> path_quat;

    // Generar cada segmento con su propio número de muestras
    for (size_t i = 0; i < waypoints_pos.size() - 1; ++i) {
        auto [seg_pos, seg_quat] = generarSegmentoScLERP(
            waypoints_pos[i], waypoints_quat[i],
            waypoints_pos[i+1], waypoints_quat[i+1],
            num_muestras_por_segmento[i]  // Usar muestras específicas para este segmento
        );
        
        // Concatenar segmento
        path_pos.insert(path_pos.end(), seg_pos.begin(), seg_pos.end());
        path_quat.insert(path_quat.end(), seg_quat.begin(), seg_quat.end());
    }

    return {path_pos, path_quat};
}

// Función principal para ambos brazos
std::pair<TrayectoriaBrazo, TrayectoriaBrazo> generarTrayectoriaCompleta(
    const std::vector<Eigen::Vector3d>& waypoints_pos_l,
    const std::vector<Eigen::Quaterniond>& waypoints_quat_l,
    const std::vector<Eigen::Vector3d>& waypoints_pos_r,
    const std::vector<Eigen::Quaterniond>& waypoints_quat_r,
    const std::vector<int>& num_muestras_por_segmento_l,  // Muestras por segmento para izquierdo
    const std::vector<int>& num_muestras_por_segmento_r)  // Muestras por segmento para derecho
{
    TrayectoriaBrazo izquierda = generarTrayectoriaBrazo(
        waypoints_pos_l, waypoints_quat_l, num_muestras_por_segmento_l);
    
    TrayectoriaBrazo derecha = generarTrayectoriaBrazo(
        waypoints_pos_r, waypoints_quat_r, num_muestras_por_segmento_r);
    
    return {izquierda, derecha};
}















int main(int argc, char *argv[]) {
    
    // Create Setup for ONNX
    OnnxModelInterface model_interface("/home/Training/training/agent_4.onnx");


    // Verificar argumentos al ejecutar
    if (argc < 5) {
        std::cerr << "Uso: " << argv[0] << " <mass> <controller> <velocity> <repetition>\n";
        return 1;
    }

    // Obtener parámetros desde línea de comandos
    std::string mass = argv[1];
    std::string controller = argv[2];
    int velocity = std::stoi(argv[3]);  // Convertir a entero
    std::string repetition = argv[4];

    // Construir ruta base
    std::string base_path = "/home/Training/MSc_UC/Data_real/Banco/";
    
    // Crear ruta completa usando filesystem (C++17)
    std::filesystem::path full_path = base_path;
    full_path /= controller;       // Añadir directorio del controlador
    full_path /= mass + "_" + repetition ;  // Formato: masa_repeticion

    // Crear directorios si no existen
    // std::filesystem::create_directories(full_path);






    // Inicializar DataLogger con la ruta dinámica
    DataLogger left_logger(full_path.c_str(), 7); // Usar .c_str() para conversión a const char*
    
    // DataLogger left_logger("/home/Training/MSc_UC/Data_real/CircunferenciaYZ_1", 7);
    
    // Create Limits for actions 
    const std::vector<float> action_space_force_low = {-30.0f, -30.0f, -30.0f};    
    const std::vector<float> action_space_force_high = {30.0f, 30.0f, 30.0f};    
    const std::vector<float> action_space_tau_low = {-3.0f, -3.0f, -3.0f};    
    const std::vector<float> action_space_tau_high = {3.0f, 3.0f, 3.0f};   
    std::vector<float> action_low;
    std::vector<float> action_high;

    build_composed_action_limits(
        action_space_force_low,
        action_space_force_high,
        action_space_tau_low,
        action_space_tau_high,  
        action_low,
        action_high
    );

    // Robot IPs
    const std::string robot_ip_l = "172.16.0.3"; // IP left robot
    const std::string robot_ip_r = "172.16.0.2"; // IP right robot

    // Grasp parameters
    const std::string homing_bool = "1"; // homing
    const std::string grasp_width = "0.02"; // width

    // Compliance parameters    
    // Low constant: 400.0, 20.0
    // High constant: 800.0 20.0
    

    // const double translational_stiffness{200.0};
    // const double rotational_stiffness{20.0};
    // Eigen::MatrixXd stiffness(6, 6), damping(6, 6);
    // stiffness.setZero();
    // stiffness.topLeftCorner(3, 3) << translational_stiffness * Eigen::MatrixXd::Identity(3, 3);
    // stiffness.bottomRightCorner(3, 3) << rotational_stiffness * Eigen::MatrixXd::Identity(3, 3);
    // damping.setZero();
    // damping.topLeftCorner(3, 3) << 2.0 * sqrt(translational_stiffness) * Eigen::MatrixXd::Identity(3, 3);
    // damping.bottomRightCorner(3, 3) << 2.0 * sqrt(rotational_stiffness) *  Eigen::MatrixXd::Identity(3, 3);
    




    // Valores individuales de rigidez translacional y rotacional
    // 200, 800 , 600
    const double kx = 200.0;
    const double ky = 200.0;
    const double kz = 200.0;

    const double krx = 20.0;
    const double kry = 20.0;
    const double krz = 20.0;    

    Eigen::MatrixXd stiffness(6, 6), damping(6, 6);
    stiffness.setZero();
    damping.setZero();

    // Crear matrices diagonales personalizadas
    Eigen::Matrix3d translational_stiffness_matrix = Eigen::Matrix3d::Zero();
    translational_stiffness_matrix(0, 0) = kx;
    translational_stiffness_matrix(1, 1) = ky;
    translational_stiffness_matrix(2, 2) = kz;

    Eigen::Matrix3d rotational_stiffness_matrix = Eigen::Matrix3d::Zero();
    rotational_stiffness_matrix(0, 0) = krx;
    rotational_stiffness_matrix(1, 1) = kry;
    rotational_stiffness_matrix(2, 2) = krz;

    // Asignar bloques a la matriz de rigidez
    stiffness.topLeftCorner(3, 3) = translational_stiffness_matrix;
    stiffness.bottomRightCorner(3, 3) = rotational_stiffness_matrix;

    // Damping crítico para cada componente (2 * sqrt(k))
    Eigen::Matrix3d translational_damping_matrix = Eigen::Matrix3d::Zero();
    translational_damping_matrix(0, 0) = 2.0 * std::sqrt(kx);
    translational_damping_matrix(1, 1) = 2.0 * std::sqrt(ky);
    translational_damping_matrix(2, 2) = 2.0 * std::sqrt(kz);

    Eigen::Matrix3d rotational_damping_matrix = Eigen::Matrix3d::Zero();
    rotational_damping_matrix(0, 0) = 2.0 * std::sqrt(krx);
    rotational_damping_matrix(1, 1) = 2.0 * std::sqrt(kry);
    rotational_damping_matrix(2, 2) = 2.0 * std::sqrt(krz);

    // Asignar bloques a la matriz de damping
    damping.topLeftCorner(3, 3) = translational_damping_matrix;
    damping.bottomRightCorner(3, 3) = rotational_damping_matrix;











  





    // // Experiment 1: Guardar en una caja

    // const double offset_y = 0.45;  // Mantenemos la separación original de 0.45m en Y
    // int i_l = 0, i_r = 0;                

    // // Configuración brazo izquierdo (7 waypoints = 6 segmentos)
    // std::vector<Eigen::Vector3d> waypoints_pos_l = {
    //     {0.3, 0.0, 0.49},  // p0_l
    //     {0.35, 0.0, 0.33 - 0.06},   // p1_l
    //     {0.4, offset_y, 0.33 - 0.06 },  // p2_l
    //     {0.4, offset_y, 0.5},  // p3_l
    //     {0.7, offset_y, 0.5},  // p4_l
    //     {0.7, offset_y, 0.33},  // p5_l
    //     {0.7, offset_y, 0.33}   // p6_l
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_l = {
    //     eulerToQuaternion(180, 0, 0),  // q0_l
    //     eulerToQuaternion(-90, 0, 0), // q1_l
    //     eulerToQuaternion(-90, 0, 0), // q2_l
    //     eulerToQuaternion(-90, 0, 0), // q3_l
    //     eulerToQuaternion(-90, 0, 0), // q4_l
    //     eulerToQuaternion(-90, 0, 0), // q5_l
    //     eulerToQuaternion(-90, 0, 0)  // q6_l
    // };

    // // Configuración brazo derecho (7 waypoints = 6 segmentos)
    // std::vector<Eigen::Vector3d> waypoints_pos_r = {
    //     {0.3, 0.0, 0.49},   // p0_r
    //     {0.35, 0.0, 0.33 - 0.05},    // p1_r
    //     {0.4, -offset_y, 0.33 - 0.05},  // p2_r
    //     {0.4, -offset_y, 0.5},  // p3_r
    //     {0.7, -offset_y, 0.5},  // p4_r
    //     {0.7, -offset_y, 0.33},  // p5_r
    //     {0.7, -offset_y, 0.33}   // p6_r
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_r = {
    //     eulerToQuaternion(180, 0, 0), // q0_r
    //     eulerToQuaternion(90, 0, 0),  // q1_r
    //     eulerToQuaternion(90, 0, 0),  // q2_r
    //     eulerToQuaternion(90, 0, 0),  // q3_r
    //     eulerToQuaternion(90, 0, 0),  // q4_r
    //     eulerToQuaternion(90, 0, 0),  // q5_r
    //     eulerToQuaternion(90, 0, 0)   // q6_r
    // };
    
    // // ESPECIFICAR MUESTRAS POR SEGMENTO (6 segmentos por brazo)
    // // Segmentos rápidos: 100 muestras (velocidad alta)
    // // Segmento lento (circunferencia): 2000 muestras (velocidad baja)
    // std::vector<int> muestras_por_segmento_l = {
    //     4000,   // Segmento 0: p0_l -> p1_l (rápido)
    //     2000,   // Segmento 1: p1_l -> p2_l (rápido)
    //     velocity,   // Segmento 2: p2_l -> p3_l (rápido)
    //     velocity,  // Segmento 3: p3_l -> p4_l (lento - circunferencia)
    //     velocity,   // Segmento 4: p4_l -> p5_l (rápido)
    //     velocity    // Segmento 5: p5_l -> p6_l (rápido)
    // };
    
    // // If you need, uncomment
    // // std::vector<int> muestras_por_segmento_r = {
    // //     2000,   // Segmento 0: p0_r -> p1_r
    // //     2000,   // Segmento 1: p1_r -> p2_r
    // //     2000,   // Segmento 2: p2_r -> p3_r
    // //     2000,  // Segmento 3: p3_r -> p4_r (circunferencia lenta)
    // //     2000,   // Segmento 4: p4_r -> p5_r
    // //     2000    // Segmento 5: p5_r -> p6_r
    // // };
    
    // // Generar trayectorias con velocidades variables
    // auto [trayectoria_izq, trayectoria_der] = generarTrayectoriaCompleta(
    //     waypoints_pos_l, waypoints_quat_l,
    //     waypoints_pos_r, waypoints_quat_r,
    //     muestras_por_segmento_l,
    //     muestras_por_segmento_l
    // );
    
    // // Descomponer (igual que antes)
    // auto& [path_pos_l, path_quat_l] = trayectoria_izq;
    // auto& [path_pos_r, path_quat_r] = trayectoria_der;
    

  











    // // Expriment 2: Dejar en un estante
    // const double offset_y = 0.4;  // Mantenemos la separación original de 0.45m en Y
    // int i_l = 0, i_r = 0;
    // // Configuración brazo izquierdo (7 waypoints = 6 segmentos)
    // std::vector<Eigen::Vector3d> waypoints_pos_l = {
    //     {0.3, 0.0, 0.49},  // p0_l
    //     {0.6, 0.0, 0.3},   // p1_l
    //     {0.6, offset_y, 0.3},  // p2_l
    //     {0.6, offset_y, 0.53}, // p3_l
    //     {0.4, offset_y, 0.53}, // p4_l
    //     {0.4, offset_y, 0.53}, // p5_l
    //     {0.4, offset_y, 0.53}  // p6_l
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_l = {
    //     eulerToQuaternion(180, 0, 0),  // q0_l
    //     eulerToQuaternion(-90, 0, 0),  // q1_l
    //     eulerToQuaternion(-90, 0, 0),  // q2_l
    //     eulerToQuaternion(-90, 0, 0),  // q3_l
    //     eulerToQuaternion(-90, 0, 0),  // q4_l
    //     eulerToQuaternion(-90, 0, 0),  // q5_l
    //     eulerToQuaternion(-90, 0, 0)   // q6_l
    // };

    // // Configuración brazo derecho (7 waypoints = 6 segmentos)
    // std::vector<Eigen::Vector3d> waypoints_pos_r = {
    //     {0.3, 0.0, 0.49},   // p0_r
    //     {0.6, 0.0, 0.3},    // p1_r
    //     {0.6, -offset_y, 0.3},  // p2_r
    //     {0.6, -offset_y, 0.53}, // p3_r
    //     {0.4, -offset_y, 0.53}, // p4_r
    //     {0.4, -offset_y, 0.53}, // p5_r
    //     {0.4, -offset_y, 0.53}  // p6_r
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_r = {
    //     eulerToQuaternion(180, 0, 0), // q0_r
    //     eulerToQuaternion(90, 0, 0),   // q1_r
    //     eulerToQuaternion(90, 0, 0),   // q2_r
    //     eulerToQuaternion(90, 0, 0),   // q3_r
    //     eulerToQuaternion(90, 0, 0),   // q4_r
    //     eulerToQuaternion(90, 0, 0),   // q5_r
    //     eulerToQuaternion(90, 0, 0)    // q6_r
    // };
    
    // // ESPECIFICAR MUESTRAS POR SEGMENTO (6 segmentos por brazo)
    // // Segmentos rápidos: 100 muestras (velocidad alta)
    // // Segmento lento (vertical): 2000 muestras (velocidad baja)
    // std::vector<int> muestras_por_segmento_l = {
    //     2000,   // Segmento 0: p0_l -> p1_l (movimiento rápido hacia adelante)
    //     2000,   // Segmento 1: p1_l -> p2_l (movimiento lateral rápido)
    //     velocity,  // Segmento 2: p2_l -> p3_l (movimiento vertical lento)
    //     velocity,   // Segmento 3: p3_l -> p4_l (movimiento hacia atrás rápido)
    //     10000,   // Segmento 4: p4_l -> p5_l (sin movimiento, mismo punto)
    //     10000    // Segmento 5: p5_l -> p6_l (sin movimiento, mismo punto)
    // };
    
    // // std::vector<int> muestras_por_segmento_r = {
    // //     100,   // Segmento 0: p0_r -> p1_r
    // //     100,   // Segmento 1: p1_r -> p2_r
    // //     2000,  // Segmento 2: p2_r -> p3_r (movimiento vertical lento)
    // //     100,   // Segmento 3: p3_r -> p4_r
    // //     100,   // Segmento 4: p4_r -> p5_r
    // //     100    // Segmento 5: p5_r -> p6_r
    // // };
    
    // // Generar trayectorias con velocidades variables
    // auto [trayectoria_izq, trayectoria_der] = generarTrayectoriaCompleta(
    //     waypoints_pos_l, waypoints_quat_l,
    //     waypoints_pos_r, waypoints_quat_r,
    //     muestras_por_segmento_l,
    //     muestras_por_segmento_l
    // );

    // // Descomponer
    // auto& [path_pos_l, path_quat_l] = trayectoria_izq;
    // auto& [path_pos_r, path_quat_r] = trayectoria_der;























    


    // // Experiment 3: Circular YZ
    // // Parámetros comunes
    // // 0.35 a 0.5
    // const double offset_y = 0.4;
    // const double radio = 0.2;
    // const int num_waypoints_circle = 40;  // Waypoints por círculo

    // int i_l = 0, i_r = 0;

    // const double x_ball = 0.35;
    // const double y_ball = 0.0;
    // const double z_ball = 0.33;

    // // ---------------------------------------------------------------
    // // PRIMERA PARTE: Trayectoria inicial (tomar la pelota)
    // // ---------------------------------------------------------------
    
    // // Primeros 4 waypoints (tomar la pelota) - Brazo izquierdo
    // std::vector<Eigen::Vector3d> waypoints_pos_l = {
    //     {0.3, 0.0, 0.49},               // p0_l
    //     {x_ball, 0.0, z_ball},          // p1_l
    //     {x_ball, offset_y + y_ball, z_ball - 0.08}, // p2_l
    //     {x_ball, offset_y + y_ball, z_ball + 0.1} // p3_l
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_l = {
    //     eulerToQuaternion(180, 0, 0),   // q0_l
    //     eulerToQuaternion(-90, 0, 0),   // q1_l
    //     eulerToQuaternion(-90, 0, 0),   // q2_l
    //     eulerToQuaternion(-90, 0, 0)    // q3_l
    // };

    // // Primeros 4 waypoints (tomar la pelota) - Brazo derecho
    // std::vector<Eigen::Vector3d> waypoints_pos_r = {
    //     {0.3, 0.0, 0.49},               // p0_r
    //     {x_ball, 0.0, z_ball},          // p1_r
    //     {x_ball, -offset_y + y_ball, z_ball - 0.08}, // p2_r
    //     {x_ball, -offset_y + y_ball, z_ball + 0.1} // p3_r
    // };

    // std::vector<Eigen::Quaterniond> waypoints_quat_r = {
    //     eulerToQuaternion(180, 0, 0),  // q0_r
    //     eulerToQuaternion(90, 0, 0),   // q1_r
    //     eulerToQuaternion(90, 0, 0),   // q2_r
    //     eulerToQuaternion(90, 0, 0)    // q3_r
    // };
    
    // // ---------------------------------------------------------------
    // // SEGUNDA PARTE: Trayectoria circular en plano Z-Y (5 círculos completos)
    // // ---------------------------------------------------------------
    
    // // Parámetros del círculo
    // const double centro_x = x_ball;
    // const double centro_z = z_ball + 0.1 + radio;
    
    // // Generar 5 círculos completos
    // const int num_circulos = 6;  // Cambiado de 5 a 6    

    // // Brazo izquierdo: 5 círculos completos
    // for (int circle = 0; circle < num_circulos; ++circle) {
    //     for (int i = 0; i <= num_waypoints_circle; ++i) {
    //         double theta = 2 * M_PI * i / num_waypoints_circle;
    //         double z = centro_z - radio * std::cos(theta);
    //         double y = offset_y + radio * std::sin(theta);
    //         waypoints_pos_l.push_back(Eigen::Vector3d(centro_x, y, z));
    //         waypoints_quat_l.push_back(eulerToQuaternion(-90, 0, 0));
    //     }
    // }

    // // Brazo derecho: 5 círculos completos
    // for (int circle = 0; circle < num_circulos; ++circle) {
    //     for (int i = 0; i <= num_waypoints_circle; ++i) {
    //         double theta = 2 * M_PI * i / num_waypoints_circle;
    //         double z = centro_z - radio * std::cos(theta);
    //         double y = -offset_y + radio * std::sin(theta);
    //         waypoints_pos_r.push_back(Eigen::Vector3d(centro_x, y, z));
    //         waypoints_quat_r.push_back(eulerToQuaternion(90, 0, 0));
    //     }
    // }

    // // ---------------------------------------------------------------
    // // SEGMENTO FINAL: Mantener posición por 10 segundos (seguridad)
    // // ---------------------------------------------------------------
    
    // // Agregar punto adicional (misma posición que el último punto)
    // waypoints_pos_l.push_back(waypoints_pos_l.back());
    // waypoints_quat_l.push_back(waypoints_quat_l.back());
    // waypoints_pos_r.push_back(waypoints_pos_r.back());
    // waypoints_quat_r.push_back(waypoints_quat_r.back());

    // // ---------------------------------------------------------------
    // // Configuración de muestras por segmento
    // // ---------------------------------------------------------------
    
    // // Calcular total de segmentos
    // const int total_segmentos_l = waypoints_pos_l.size() - 1;
    // const int total_segmentos_r = waypoints_pos_r.size() - 1;
    
    // // Verificar consistencia
    // if (total_segmentos_l != total_segmentos_r) {
    //     throw std::runtime_error("Número de segmentos diferente entre brazos");
    // }
    
    // // Configurar muestras por segmento
    // std::vector<int> muestras_por_segmento_l(total_segmentos_l);
    // std::vector<int> muestras_por_segmento_r(total_segmentos_r);
    
    // // Segmentos iniciales (rápidos): primeros 3 segmentos (waypoints 0→1, 1→2, 2→3)
    // for (int i = 0; i < 3; ++i) {
    //     muestras_por_segmento_l[i] = 5000;  // Movimiento rápido
    //     muestras_por_segmento_r[i] = 5000;  // Movimiento rápido
    // }
    
    // // Segmento de transición (índice 3): waypoint 3→4 (p3_l → primer punto circular)
    // muestras_por_segmento_l[3] = 5000;
    // muestras_por_segmento_r[3] = 5000;

    // // ---------------------------------------------------------------
    // // CONFIGURACIÓN DE VELOCIDAD POR CÍRCULO (AJUSTAR VALORES SEGÚN NECESIDAD)
    // // ---------------------------------------------------------------
    // // Define la duración de cada círculo individualmente (en muestras)
    // // const std::vector<int> muestras_por_circulo = {
    // //     3500,   // Círculo 1: 5 segundos
    // //     3000,   // Círculo 2: 3 segundos
    // //     2500,   // Círculo 3: 7 segundos
    // //     2000,   // Círculo 4: 2 segundos
    // //     1750    // Círculo 5: 6 segundos
    // // };

    // const std::vector<int> muestras_por_circulo = {
    //     velocity,   // Círculo 1: 5 segundos
    //     velocity,   // Círculo 2: 3 segundos
    //     velocity,   // Círculo 3: 7 segundos
    //     velocity,   // Círculo 4: 2 segundos               
    //     velocity,    // Círculo 5: 6 segundos
    //     velocity    // Círculo 5: 6 segundos

    // };
    
    // // Verificar que coincida el número de círculos
    // if (muestras_por_circulo.size() != num_circulos) {
    //     throw std::runtime_error("Número de círculos no coincide con configuración de velocidad");
    // }

    // // Calcular muestras por segmento para cada círculo
    // const int segmentos_por_circulo = num_waypoints_circle;
    
    // // Índice de inicio de los segmentos circulares
    // int segmento_actual = 4;  // Primer segmento circular
    
    // // Recorrer cada círculo y configurar sus segmentos
    // for (int circle = 0; circle < num_circulos; ++circle) {
    //     const int muestras_por_segmento = muestras_por_circulo[circle] / segmentos_por_circulo;
        
    //     // Configurar todos los segmentos de este círculo
    //     for (int s = 0; s < segmentos_por_circulo; ++s) {
    //         muestras_por_segmento_l[segmento_actual] = muestras_por_segmento;
    //         muestras_por_segmento_r[segmento_actual] = muestras_por_segmento;
    //         segmento_actual++;
    //     }
    // }

    // // Último segmento: mantener posición por 10 segundos (10,000 muestras)
    // muestras_por_segmento_l[total_segmentos_l - 1] = 10000;
    // muestras_por_segmento_r[total_segmentos_r - 1] = 10000;

    // // ---------------------------------------------------------------
    // // Generar trayectorias completas con control de velocidad por segmento
    // // ---------------------------------------------------------------
    // auto [trayectoria_izq, trayectoria_der] = generarTrayectoriaCompleta(
    //     waypoints_pos_l, waypoints_quat_l,
    //     waypoints_pos_r, waypoints_quat_r,
    //     muestras_por_segmento_l,
    //     muestras_por_segmento_r
    // );

    // // Descomponer en componentes
    // auto& [path_pos_l, path_quat_l] = trayectoria_izq;
    // auto& [path_pos_r, path_quat_r] = trayectoria_der;





















    


    // Experiment 4: Circular XY
    // Parámetros comunes
    const double offset_y = 0.45;
    const double radio = 0.15;
    const int num_waypoints_circle = 40;  // Waypoints por círculo

    int i_l = 0, i_r = 0;

    const double x_ball = 0.35;
    const double y_ball = 0.0;
    const double z_ball = 0.33;

    // ---------------------------------------------------------------
    // PRIMERA PARTE: Trayectoria inicial (tomar la pelota)
    // ---------------------------------------------------------------
    
    // Primeros 4 waypoints (tomar la pelota) - Brazo izquierdo
    std::vector<Eigen::Vector3d> waypoints_pos_l = {
        {0.3, 0.0, 0.49},               // p0_l
        {x_ball, 0.0, z_ball},          // p1_l
        {x_ball, offset_y + y_ball, z_ball - 0.08}, // p2_l
        {x_ball, offset_y + y_ball, z_ball + 0.1} // p3_l
    };

    std::vector<Eigen::Quaterniond> waypoints_quat_l = {
        eulerToQuaternion(180, 0, 0),   // q0_l
        eulerToQuaternion(-90, 0, 0),   // q1_l
        eulerToQuaternion(-90, 0, 0),   // q2_l
        eulerToQuaternion(-90, 0, 0)    // q3_l
    };

    // Primeros 4 waypoints (tomar la pelota) - Brazo derecho
    std::vector<Eigen::Vector3d> waypoints_pos_r = {
        {0.3, 0.0, 0.49},               // p0_r
        {x_ball, 0.0, z_ball},          // p1_r
        {x_ball, -offset_y + y_ball, z_ball - 0.08}, // p2_r
        {x_ball, -offset_y + y_ball, z_ball + 0.1} // p3_r
    };

    std::vector<Eigen::Quaterniond> waypoints_quat_r = {
        eulerToQuaternion(180, 0, 0),  // q0_r
        eulerToQuaternion(90, 0, 0),   // q1_r
        eulerToQuaternion(90, 0, 0),   // q2_r
        eulerToQuaternion(90, 0, 0)    // q3_r
    };
    
    // ---------------------------------------------------------------
    // SEGUNDA PARTE: Trayectoria circular en plano Z-Y (5 círculos completos)
    // ---------------------------------------------------------------
    
    // Parámetros del círculo
    const double centro_x = x_ball + 0.1;
    const double centro_z = z_ball + 0.1;
    
    // Generar 5 círculos completos
    const int num_circulos = 6;  // Cambiado de 5 a 6    

    // Brazo izquierdo: 5 círculos completos
    for (int circle = 0; circle < num_circulos; ++circle) {
        for (int i = 0; i <= num_waypoints_circle; ++i) {
            double theta = 2 * M_PI * i / num_waypoints_circle;
            double x = centro_x - radio * std::cos(theta);
            double y = offset_y + radio * std::sin(theta);
            waypoints_pos_l.push_back(Eigen::Vector3d(x, y, centro_z));
            waypoints_quat_l.push_back(eulerToQuaternion(-90, 0, 0));
        }
    }

    // Brazo derecho: 5 círculos completos
    for (int circle = 0; circle < num_circulos; ++circle) {
        for (int i = 0; i <= num_waypoints_circle; ++i) {
            double theta = 2 * M_PI * i / num_waypoints_circle;
            double x = centro_x - radio * std::cos(theta);
            double y = -offset_y + radio * std::sin(theta);
            waypoints_pos_r.push_back(Eigen::Vector3d(x, y, centro_z));
            waypoints_quat_r.push_back(eulerToQuaternion(90, 0, 0));
        }
    }

    // ---------------------------------------------------------------
    // SEGMENTO FINAL: Mantener posición por 10 segundos (seguridad)
    // ---------------------------------------------------------------
    
    // Agregar punto adicional (misma posición que el último punto)
    waypoints_pos_l.push_back(waypoints_pos_l.back());
    waypoints_quat_l.push_back(waypoints_quat_l.back());
    waypoints_pos_r.push_back(waypoints_pos_r.back());
    waypoints_quat_r.push_back(waypoints_quat_r.back());

    // ---------------------------------------------------------------
    // Configuración de muestras por segmento
    // ---------------------------------------------------------------
    
    // Calcular total de segmentos
    const int total_segmentos_l = waypoints_pos_l.size() - 1;
    const int total_segmentos_r = waypoints_pos_r.size() - 1;
    
    // Verificar consistencia
    if (total_segmentos_l != total_segmentos_r) {
        throw std::runtime_error("Número de segmentos diferente entre brazos");
    }
    
    // Configurar muestras por segmento
    std::vector<int> muestras_por_segmento_l(total_segmentos_l);
    std::vector<int> muestras_por_segmento_r(total_segmentos_r);
    
    // Segmentos iniciales (rápidos): primeros 3 segmentos (waypoints 0→1, 1→2, 2→3)
    for (int i = 0; i < 3; ++i) {
        muestras_por_segmento_l[i] = 5000;  // Movimiento rápido
        muestras_por_segmento_r[i] = 5000;  // Movimiento rápido
    }
    
    // Segmento de transición (índice 3): waypoint 3→4 (p3_l → primer punto circular)
    muestras_por_segmento_l[3] = 5000;
    muestras_por_segmento_r[3] = 5000;

    // ---------------------------------------------------------------
    // CONFIGURACIÓN DE VELOCIDAD POR CÍRCULO (AJUSTAR VALORES SEGÚN NECESIDAD)
    // ---------------------------------------------------------------
    // Define la duración de cada círculo individualmente (en muestras)
    // const std::vector<int> muestras_por_circulo = {
    //     3500,   // Círculo 1: 5 segundos
    //     3000,   // Círculo 2: 3 segundos
    //     2500,   // Círculo 3: 7 segundos
    //     2000,   // Círculo 4: 2 segundos
    //     1750    // Círculo 5: 6 segundos
    // };

    const std::vector<int> muestras_por_circulo = {
        velocity,   // Círculo 1: 5 segundos
        velocity,   // Círculo 2: 3 segundos
        velocity,   // Círculo 3: 7 segundos
        velocity,   // Círculo 4: 2 segundos               
        velocity,    // Círculo 5: 6 segundos
        velocity    // Círculo 5: 6 segundos

    };
    
    // Verificar que coincida el número de círculos
    if (muestras_por_circulo.size() != num_circulos) {
        throw std::runtime_error("Número de círculos no coincide con configuración de velocidad");
    }

    // Calcular muestras por segmento para cada círculo
    const int segmentos_por_circulo = num_waypoints_circle;
    
    // Índice de inicio de los segmentos circulares
    int segmento_actual = 4;  // Primer segmento circular
    
    // Recorrer cada círculo y configurar sus segmentos
    for (int circle = 0; circle < num_circulos; ++circle) {
        const int muestras_por_segmento = muestras_por_circulo[circle] / segmentos_por_circulo;
        
        // Configurar todos los segmentos de este círculo
        for (int s = 0; s < segmentos_por_circulo; ++s) {
            muestras_por_segmento_l[segmento_actual] = muestras_por_segmento;
            muestras_por_segmento_r[segmento_actual] = muestras_por_segmento;
            segmento_actual++;
        }
    }

    // Último segmento: mantener posición por 10 segundos (10,000 muestras)
    muestras_por_segmento_l[total_segmentos_l - 1] = 10000;
    muestras_por_segmento_r[total_segmentos_r - 1] = 10000;

    // ---------------------------------------------------------------
    // Generar trayectorias completas con control de velocidad por segmento
    // ---------------------------------------------------------------
    auto [trayectoria_izq, trayectoria_der] = generarTrayectoriaCompleta(
        waypoints_pos_l, waypoints_quat_l,
        waypoints_pos_r, waypoints_quat_r,
        muestras_por_segmento_l,                        
        muestras_por_segmento_r
    );

    // Descomponer en componentes
    auto& [path_pos_l, path_quat_l] = trayectoria_izq;
    auto& [path_pos_r, path_quat_r] = trayectoria_der;















































    // Path Planning Ball
    // Crear path para la media de posiciones
    std::vector<Eigen::Vector3d> path_pos_melon;
    path_pos_melon.reserve(path_pos_l.size());

    // Calcular la media punto a punto
    for (size_t i = 0; i < path_pos_l.size(); ++i) {
        Eigen::Vector3d punto_medio = (path_pos_l[i] + path_pos_r[i]) / 2.0;
        path_pos_melon.push_back(punto_medio);
}
















    try {
        // Connect to robot
        franka::Robot robot_l(robot_ip_l);
        franka::Robot robot_r(robot_ip_r);
        double grasping_width = std::stod(grasp_width);

        // Init Grasp
        // franka::Gripper gripper_l(robot_ip_l);
        // std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(5000));
        // gripper_l.homing();
        // std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(1000));
        // if (!gripper_l.grasp(grasping_width, 0.05, 80)) {
        //   std::cout << "Failed to grasp object." << std::endl;
        //   return -1;
        // }   

        // franka::Gripper gripper_r(robot_ip_r);
        // std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(5000));
        // gripper_r.homing();
        // std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(1000));
        // if (!gripper_r.grasp(grasping_width, 0.05, 80)) {
        //   std::cout << "Failed to grasp object." << std::endl;
        //   return -1;
        // }

        setDefaultBehavior(robot_l);
        setDefaultBehavior(robot_r);

        franka::Model model_l = robot_l.loadModel();
        franka::Model model_r = robot_r.loadModel();

        franka::RobotState initial_state_l = robot_l.readOnce();
        franka::RobotState initial_state_r = robot_r.readOnce();

        // Initial measures Left Arm
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> q_l(initial_state_l.q.data()); // qpos_l
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq_l(initial_state_l.dq.data()); // qvel_l
        Eigen::Affine3d transform_l(Eigen::Matrix4d::Map(initial_state_l.O_T_EE.data()));
        Eigen::Vector3d xpos_l(transform_l.translation()); // xpos_l
        Eigen::Quaterniond xquat_l(transform_l.rotation());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_l(initial_state_l.tau_ext_hat_filtered.data()); // tau_ext_l
        std::array<double, 7> gravity_array_l = model_l.gravity(initial_state_l);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity_l(gravity_array_l.data());
        std::array<double, 7> coriolis_array_l = model_l.coriolis(initial_state_l);
        std::array<double, 42> jacobian_array_l = model_l.zeroJacobian(franka::Frame::kEndEffector, initial_state_l);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis_l(coriolis_array_l.data());
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian_l(jacobian_array_l.data());
        Eigen::Matrix<double, 6, 1> xvel_l = jacobian_l * dq_l;
        Eigen::Matrix<double, 6, 1> force_ext_ee_l = (jacobian_l * jacobian_l.transpose()).ldlt().solve(jacobian_l * tau_ext_l);
        Eigen::VectorXd tau_ic_l = Eigen::VectorXd::Zero(7);  // Torque de control de impedancia 
        Eigen::VectorXd tau_rl_l = Eigen::VectorXd::Zero(7);   // Torque de RL

        // Initial measures Right Arm
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> q_r(initial_state_r.q.data()); // qpos_r
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq_r(initial_state_r.dq.data()); // qvel_r
        Eigen::Affine3d transform_r(Eigen::Matrix4d::Map(initial_state_r.O_T_EE.data()));
        Eigen::Vector3d xpos_r(transform_r.translation()); // xpos_r
        Eigen::Quaterniond xquat_r(transform_r.rotation());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_r(initial_state_r.tau_ext_hat_filtered.data()); // tau_ext_r
        std::array<double, 7> gravity_array_r = model_r.gravity(initial_state_r);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity_r(gravity_array_r.data());
        std::array<double, 7> coriolis_array_r = model_r.coriolis(initial_state_r);
        std::array<double, 42> jacobian_array_r = model_r.zeroJacobian(franka::Frame::kEndEffector, initial_state_r);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis_r(coriolis_array_r.data());
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian_r(jacobian_array_r.data());
        Eigen::Matrix<double, 6, 1> xvel_r = jacobian_r * dq_r;
        Eigen::Matrix<double, 6, 1> force_ext_ee_r = (jacobian_r * jacobian_r.transpose()).ldlt().solve(jacobian_r * tau_ext_r);
        Eigen::VectorXd tau_ic_r = Eigen::VectorXd::Zero(7);  // Torque de control de impedancia 
        Eigen::VectorXd tau_rl_r = Eigen::VectorXd::Zero(7);   // Torque de RL

        // For log
         Eigen::Vector3d xpos_l_save(transform_l.translation()); // xpos_r
         Eigen::Vector3d xpos_r_save(transform_r.translation()); // xpos_r
        
        // RL parameters and vars
        // Eigen::Vector3d xpos_offset_l(0.0, -0.45, 0.1);                              
        // Eigen::Vector3d xpos_offset_r(0.0, 0.45, 0.1);
        Eigen::Vector3d xpos_offset_l(0.0, -0.34, -0.0);                              
                    
        Eigen::Vector3d xpos_offset_r(0.0, 0.34, 0.0);

        Eigen::Vector3d xpos_offset_melon_l(0.0, 0.1, 0.0);                              
        Eigen::Vector3d xpos_offset_melon_r(0.0, -0.1, 0.0);
        Eigen::Vector3d xpos_offset_melon(0.0, 0.0, 0.1);

        // Local offset
        const Eigen::Vector3d offset_flange(0.0, 0.0, 0.0);  // Ejemplo: 10cm en Z

        xpos_l_save = xpos_l + transform_l.linear() * offset_flange;
        xpos_r_save = xpos_r + transform_r.linear() * offset_flange;


        Eigen::VectorXd tau_task_l = Eigen::VectorXd::Zero(7);  
        Eigen::VectorXd tau_task_r = Eigen::VectorXd::Zero(7);  

        Eigen::VectorXd tau_d_l = Eigen::VectorXd::Zero(7);    
        Eigen::VectorXd tau_d_r = Eigen::VectorXd::Zero(7);

        Eigen::Vector3d xpos_d_l = path_pos_l[i_l];  // Obtén la muestra actual
        Eigen::Vector3d xpos_d_r = path_pos_l[i_r];  // Obtén la muestra actual

        Eigen::Quaterniond xquat_d_l(path_quat_l[i_l]);
        Eigen::Quaterniond xquat_d_r(path_quat_r[i_r]);

        // Melon
        Eigen::Vector3d xpos_melon = (xpos_l + xpos_offset_l + xpos_r + xpos_offset_r) / 2.0;
        Eigen::Vector3d xpos_melon_d = path_pos_l[i_l];  // Obtén la muestra actual

        robot_l.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},   
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});

        robot_r.setCollisionBehavior({{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}},
                                    {{100.0, 100.0, 100.0, 100.0, 100.0, 100.0}});    
         
        // Init torques
        Eigen::VectorXd tau_smoothed_l = Eigen::VectorXd::Zero(7);   // Torque de RL
        Eigen::VectorXd tau_smoothed_g_l = Eigen::VectorXd::Zero(7);   // Torque de RL

        // Definir los límites
        Eigen::VectorXd upper_limits = (Eigen::VectorXd(7) << 87, 87, 87, 87, 12, 12, 12).finished();
        Eigen::VectorXd lower_limits = (Eigen::VectorXd(7) << -87, -87, -87, -87, -12, -12, -12).finished();

        Eigen::Matrix<double, 7, 1> tau_action_l = Eigen::Matrix<double, 7, 1>::Zero(); // Torque de acción de RL 

        Eigen::VectorXd tau_smoothed_r = Eigen::VectorXd::Zero(7);   // Torque de RL
        Eigen::Matrix<double, 7, 1> tau_action_r = Eigen::Matrix<double, 7, 1>::Zero(); // Torque de acción de RL 
        Eigen::VectorXd tau_smoothed_g_r = Eigen::VectorXd::Zero(7);   // Torque de RL

        // Init observation
        SharedObservation shared_data;

        // shared_data.update_left(
        //         xpos_l + xpos_offset_l, xpos_d_l + xpos_offset_l,
        //         xquat_l, xquat_d_l,
        //         xvel_l,
        //         force_ext_ee_l,
        //         tau_action_l);
                    
        // shared_data.update_right(
        //         xpos_r + xpos_offset_r, xpos_d_r + xpos_offset_r,
        //         xquat_r, xquat_d_r,
        //         xvel_r,
        //         force_ext_ee_r,xpos_z0.333039
        //         tau_action_r);       
    
        // shared_data.update_melon(xpos_melon, xpos_melon_d + xpos_offset_melon);

        shared_data.update_left(
                xpos_l + xpos_offset_l, xpos_d_l + xpos_offset_l,
                xquat_l, xquat_d_l,
                xvel_l,
                force_ext_ee_l,
                tau_action_l);
                    
        shared_data.update_right(
                xpos_r + xpos_offset_r, xpos_d_r + xpos_offset_r,
                xquat_r, xquat_d_r,
                xvel_r,
                force_ext_ee_r,
                tau_action_r);       
    
        // shared_data.update_melon(xpos_melon, xpos_melon_d);
        shared_data.update_melon(xpos_l_save + xpos_offset_l, xpos_melon_d);

        std::vector<float> full_obs = shared_data.get_full_observation();
    
        const int print_interval = 100;

        // printObservation(full_obs);   

      // Left Callback Control -------------------------------------------------------------------------------------------
      std::function<franka::Torques(const franka::RobotState&, franka::Duration)>
          impedance_control_callback_l = [&](const franka::RobotState& robot_state_l,
                                          franka::Duration duration) -> franka::Torques {

        // Update targets from path planning
        xpos_d_l = path_pos_l[i_l];  // Obtén la muestra actual
        xpos_melon_d = path_pos_melon[i_l];  // Obtén la muestra actual
        xquat_d_l = path_quat_l[i_l]    ;
        i_l = i_l + 1;
        
        // Measurement of the state variables of the robot -----------------------------------------------------------
        coriolis_array_l = model_l.coriolis(robot_state_l);
        jacobian_array_l = model_l.zeroJacobian(franka::Frame::kEndEffector, robot_state_l);

        // Convert to Eigen
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis_l(coriolis_array_l.data());
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian_l(jacobian_array_l.data());

        // Masures for input data -------------------------------------------------------------------------------------------
        // Left [xpos, xpos_d, xquat, xquat_d, xvel, F_ext y F_ant] 
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> q_l(robot_state_l.q.data());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq_l(robot_state_l.dq.data());
        Eigen::Affine3d transform_l(Eigen::Matrix4d::Map(robot_state_l.O_T_EE.data()));
        Eigen::Vector3d xpos_l(transform_l.translation());
        Eigen::Quaterniond xquat_l(transform_l.rotation());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_l(robot_state_l.tau_ext_hat_filtered.data()); // tau_ext_l
        std::array<double, 7> gravity_array_l = model_l.gravity(robot_state_l);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity_l(gravity_array_l.data());
        Eigen::Matrix<double, 6, 1> xvel_l = jacobian_l * dq_l;
        Eigen::Matrix<double, 6, 1> force_ext_ee_l = (jacobian_l * jacobian_l.transpose()).ldlt().solve(jacobian_l * tau_ext_l);

        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_J_l(robot_state_l.tau_J.data());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_J_desired_l(robot_state_l.tau_J_d.data());

        // xpos_l = xpos_l + transform_l.linear() * offset_flange;
        Eigen::Vector3d xpos_melon = (xpos_l + xpos_offset_l + shared_data.xpos_r) / 2.0;

        // xpos_l_save = xpos_l + transform_l.linear() * offset_flange + xpos_offset_l;
        xpos_l_save = xpos_l + transform_l.linear() * offset_flange;





        // Update Observation
        // shared_data.update_left(
        //         xpos_l + xpos_offset_l, xpos_d_l + xpos_offset_l,
        //         xquat_l, xquat_d_l,
        //         xvel_l,
        //         force_ext_ee_l,
        //         tau_action_l);

        // shared_data.update_melon(xpos_melon, xpos_melon_d + xpos_offset_melon);

        shared_data.update_left(
                xpos_l + xpos_offset_l, xpos_d_l + xpos_offset_l,
                xquat_l, xquat_d_l,
                xvel_l,
                force_ext_ee_l,
                tau_action_l);

        // shared_data.update_melon(xpos_melon, xpos_melon_d);
        shared_data.update_melon(xpos_l_save + xpos_offset_l, xpos_melon_d);

                
        full_obs = shared_data.get_full_observation();
        
        if (i_l % print_interval == 0) {
            std::cout << "Arm: Left " << std::endl;
            printObservation(full_obs);   
        }

        // Generate input data
        std::vector<Ort::Value> input_tensors_l;
        for (const auto& shape : model_interface.get_input_shapes()) {

        // Create  input tensor
        input_tensors_l.emplace_back(Ort::Value::CreateTensor<float>(
            model_interface.get_memory_info(),
            full_obs.data(),
            full_obs.size(),
            shape.data(),
            shape.size()    
        ));
    }
    
        //  Obtain output of controller -----------------------------------------------------------------------------------
        Ort::RunOptions run_options;
        auto output_tensors_l = model_interface.get_session().Run(
            run_options,
            model_interface.get_input_names().data(),
            input_tensors_l.data(),
            model_interface.get_num_inputs(),
            model_interface.get_output_names().data(),
            model_interface.get_num_outputs()
        );

        // 1. Obtener el array completo de acciones normalizadas (14 elementos: 7 izquierda + 7 derecha)
        float* acciones_normalizadas_l = output_tensors_l[0].GetTensorMutableData<float>();  // Asume que el output contiene ambos brazos
        size_t size = 12;  // Wrench left and right

        std::vector<float> acciones_reales_l = desnormalizar_acciones(
            acciones_normalizadas_l, 
            size,
            action_low,
            action_high
        );

        // Calculate torque add
        Eigen::Matrix<double, 6, 1> force_ee_l;

        for (int i = 0; i < 6; ++i) {
            force_ee_l(i) = static_cast<double>(acciones_reales_l[i]);
        }

        // Only Fz element
        force_ee_l.setZero();          // Inicializar todo a cero
        force_ee_l(2) = acciones_reales_l[2]; // Copiar el valor de Fz


        tau_action_l = jacobian_l.transpose() * force_ee_l;

        // compute error to desired equilibrium pose
        // position error
        Eigen::Matrix<double, 6, 1> error_l;
        error_l.head(3) << xpos_l - xpos_d_l;

        // orientation error
        // "difference" quaternion
        if (xquat_d_l.coeffs().dot(xquat_l.coeffs()) < 0.0) {
          xquat_l.coeffs() << -xquat_l.coeffs();
        }

        // "difference" quaternion
        Eigen::Quaterniond error_quaternion_l(xquat_l.inverse() * xquat_d_l);
        error_l.tail(3) << error_quaternion_l.x(), error_quaternion_l.y(), error_quaternion_l.z();
        // Transform to base frame
        error_l.tail(3) << -transform_l.rotation() * error_l.tail(3);

        // compute control
        Eigen::VectorXd tau_task_l(7), tau_d_l(7);

        // ------------------------ Add part --------------------------
        // Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_filtered_l(robot_state_l.tau_ext_hat_filtered.data());

        // Spring damper system with damping ratio=1
        // Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_filtered_l(robot_state_l.tau_ext_hat_filtered.data());
        tau_task_l << jacobian_l.transpose() * (-stiffness * error_l - damping * (jacobian_l * dq_l)) + coriolis_l ;//+ tau_ext_filtered_l;
        // tau_d_l << tau_task_l + coriolis_l + tau_ext_filtered_l ;

        double factor_l = (i_l >= 10000) ? 1.0 : 0.0;
        tau_d_l = tau_task_l + (factor_l * tau_action_l); //+ gravity_l;
    
        // Saturation part (variance and absolute)
        // tau_smoothed_l = tau_smoothed_l + (tau_d_l - tau_smoothed_g_l).cwiseMin(0.1).cwiseMax(-0.1);  

        tau_smoothed_l = tau_smoothed_l + (tau_d_l - tau_smoothed_l).cwiseMin(0.1).cwiseMax(-0.1) + gravity_l;  

        tau_smoothed_l = tau_smoothed_l.cwiseMin(upper_limits).cwiseMax(lower_limits) - gravity_l;
            
        // tau_smoothed_g_l = tau_smoothed_l + gravity_l;

        std::array<double, 7> tau_d_array_l{};
        Eigen::VectorXd::Map(&tau_d_array_l[0], 7) = tau_smoothed_l;



        left_logger.logData(
            xpos_l_save + xpos_offset_l,  // Eigen::Vector3d
            xpos_melon_d,           // Eigen::Vector3d
            tau_task_l,
            tau_smoothed_l,
            dq_l,
            tau_task_l,
            tau_smoothed_l,
            dq_l);

        return tau_d_array_l;
      };


      // Right Callback Control -------------------------------------------------------------------------------------------
      std::function<franka::Torques(const franka::RobotState&, franka::Duration)>
          impedance_control_callback_r = [&](const franka::RobotState& robot_state_r,
                                          franka::Duration duration) -> franka::Torques {

        // Update targets from path planning
        Eigen::Vector3d xpos_d_r = path_pos_r[i_r];  // Obtén la muestra actual
        Eigen::Quaterniond xquat_d_r(path_quat_r[i_r]); 
        i_r = i_r +1; 
                         
        // Measurement of state vars of the robot -----------------------------------------------------------
        coriolis_array_r = model_r.coriolis(robot_state_r);
        jacobian_array_r = model_r.zeroJacobian(franka::Frame::kEndEffector, robot_state_r);

        Eigen::Map<const Eigen::Matrix<double, 7, 1>> coriolis_r(coriolis_array_r.data());
        Eigen::Map<const Eigen::Matrix<double, 6, 7>> jacobian_r(jacobian_array_r.data());

        // Right [sin(qpos_r), cos(qpos_r), qvel_r, xpos_r, xvel_r, xquat_r, tau_ic_r, gravity_r, tau_rl_r, tau_ext_r]
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> q_r(robot_state_r.q.data());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> dq_r(robot_state_r.dq.data());
        Eigen::Affine3d transform_r(Eigen::Matrix4d::Map(robot_state_r.O_T_EE.data()));
        Eigen::Vector3d xpos_r(transform_r.translation()); // xpos_r
        Eigen::Quaterniond xquat_r(transform_r.rotation());
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_r(robot_state_r.tau_ext_hat_filtered.data()); // tau_ext_r
        std::array<double, 7> gravity_array_r = model_r.gravity(robot_state_r);
        Eigen::Map<const Eigen::Matrix<double, 7, 1>> gravity_r(gravity_array_r.data());
        Eigen::Matrix<double, 6, 1> xvel_r = jacobian_r * dq_r;
        Eigen::Matrix<double, 6, 1> force_ext_ee_r = (jacobian_r * jacobian_r.transpose()).ldlt().solve(jacobian_r * tau_ext_r);


        // xpos_r = xpos_r + transform_r.linear() * offset_flange;

        // Update Obsvervation
        // shared_data.update_right(
        //         xpos_r + xpos_offset_r, xpos_d_r + xpos_offset_r,
        //         xquat_r, xquat_d_r,
        //         xvel_r,
        //         force_ext_ee_r,
        //         tau_action_r);

        shared_data.update_right(
                xpos_r + xpos_offset_r, xpos_d_r + xpos_offset_r,
                xquat_r, xquat_d_r,
                xvel_r,
                force_ext_ee_r,
                tau_action_r);
        
        full_obs = shared_data.get_full_observation();

        // Generate input data
        std::vector<Ort::Value> input_tensors_r;
        for (const auto& shape : model_interface.get_input_shapes()) {
        // Crear tensor de entrada con formato onnx
        input_tensors_r.emplace_back(Ort::Value::CreateTensor<float>(
            model_interface.get_memory_info(),
            full_obs.data(),
            full_obs.size(),
            shape.data(),
            shape.size()
        ));
    }

        Ort::RunOptions run_options;
        auto output_tensors_r = model_interface.get_session().Run(
            run_options,
            model_interface.get_input_names().data(),
            input_tensors_r.data(),
            model_interface.get_num_inputs(),
            model_interface.get_output_names().data(),
            model_interface.get_num_outputs()
        );
  
        // 1. Obtener el array completo de acciones normalizadas (14 elementos: 7 izquierda + 7 derecha)
        float* acciones_normalizadas_r = output_tensors_r[0].GetTensorMutableData<float>();  // Asume que el output contiene ambos brazos
        size_t size = 12;  // Wrench left and right

        std::vector<float> acciones_reales_r = desnormalizar_acciones(
            acciones_normalizadas_r, 
            size,
            action_low,
            action_high
        );

        // Calculate torque add
        Eigen::Matrix<double, 6, 1> force_ee_r;

        for (int i = 0; i < 6; ++i) {
            force_ee_r(i) = static_cast<double>(acciones_reales_r[i + 6]);
        }

        force_ee_r.setZero();          // Inicializar todo a cero
        force_ee_r(2) = acciones_reales_r[2]; // Copiar el valor de Fz

        tau_action_r = jacobian_r.transpose() * force_ee_r;

        // compute error to desired equilibrium pose
        // position error
        Eigen::Matrix<double, 6, 1> error_r;
        error_r.head(3) << xpos_r - xpos_d_r;

        // orientation error
        // "difference" quaternion
        if (xquat_d_r.coeffs().dot(xquat_r.coeffs()) < 0.0) {
          xquat_r.coeffs() << -xquat_r.coeffs();
        }
        // "difference" quaternion
        Eigen::Quaterniond error_quaternion_r(xquat_r.inverse() * xquat_d_r);
        error_r.tail(3) << error_quaternion_r.x(), error_quaternion_r.y(), error_quaternion_r.z();
        // Transform to base frame
        error_r.tail(3) << -transform_r.rotation() * error_r.tail(3);

        // compute control
        Eigen::VectorXd tau_task_r(7), tau_d_r(7);

        // Spring damper system with damping ratio=1

        // Eigen::Map<const Eigen::Matrix<double, 7, 1>> tau_ext_filtered_r(robot_state_r.tau_ext_hat_filtered.data());
        tau_task_r << jacobian_r.transpose() * (-stiffness * error_r - damping * (jacobian_r * dq_r)) + coriolis_r ; //+ tau_ext_filtered_r;
        //tau_d_r << tau_task_r + coriolis_r + tau_ext_filtered_r;
        // tau_d_r << tau_task_r + coriolis_r; // + tau_action_r;
        // tau_d_r << coriolis_r; // + tau_action_r;



        double factor_r = (i_r >= 10000) ? 1.0 : 0.0;
        tau_d_r = tau_task_r + (factor_r * tau_action_r); //+ gravity_r;

        // Saturation part
        tau_smoothed_r = tau_smoothed_r + (tau_d_r - tau_smoothed_r).cwiseMin(0.1).cwiseMax(-0.1) + gravity_r;  

        tau_smoothed_r = tau_smoothed_r.cwiseMin(upper_limits).cwiseMax(lower_limits) - gravity_r;

        std::array<double, 7> tau_d_array_r{};
        Eigen::VectorXd::Map(&tau_d_array_r[0], 7) = tau_smoothed_r;

        // tau_smoothed_g_r = tau_smoothed_r + gravity_r;
 

        // right_logger.logData(
        // xpos_r + xpos_offset_r,
        // xpos_d_r + xpos_offset_r,            // Eigen::Vector3d
        // xpos_melon,
        // xpos_melon_d + xpos_offset_melon,
        // tau_smoothed_r              // Eigen::VectorXd (7 elementos)
        // );  
        
        
        return tau_d_array_r;
      };

      // start real-time control loop
      std::cout << "WARNING: Collision thresholds are set to high values. "
                << "Make sure you have the user stop at hand!" << std::endl
                << "After starting try to push the robot and see how it reacts." << std::endl
                << "Press Enter to continue..." << std::endl;
      std::cin.ignore();
    
    // Create threads
      std::thread thread_left(controlRobot, std::ref(robot_l), std::ref(impedance_control_callback_l));
      std::thread thread_right(controlRobot, std::ref(robot_r), std::ref(impedance_control_callback_r));

    // Run threads
        thread_left.join();
        thread_right.join();


    } catch (const franka::Exception& ex) {

      // print exception
      std::cout << ex.what() << std::endl;
    }

    return 0;
  }



