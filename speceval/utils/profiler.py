import subprocess
import os

class NsightProfiler:
    """Automates Nsight Systems profiling for TensorRT-LLM kernels."""
    
    def __init__(self, output_dir: str = "profiling_reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def profile_command(self, command: str, report_name: str):
        """Runs a command under nsys profiling."""
        output_path = os.path.join(self.output_dir, f"{report_name}.nsys-rep")
        
        # Standard nsys command for kernel profiling
        nsys_cmd = [
            "nsys", "profile",
            "-o", output_path,
            "--force-overwrite", "true",
            "--stats", "true",
            "--trace", "cuda,nvtx,osrt"
        ] + command.split()
        
        print(f"Executing: {' '.join(nsys_cmd)}")
        try:
            subprocess.run(nsys_cmd, check=True)
            print(f"Profile saved to {output_path}")
        except FileNotFoundError:
            print("Error: 'nsys' command not found. Ensure NVIDIA Nsight Systems is installed.")
        except subprocess.CalledProcessError as e:
            print(f"Profiling failed: {e}")

    def generate_summary(self, report_path: str):
        """Uses nsys stats to generate a summary of kernel execution times."""
        # This would typically use 'nsys stats' to parse the report
        stats_cmd = ["nsys", "stats", "--report", "cuda_gpu_kern_sum", report_path]
        subprocess.run(stats_cmd)
