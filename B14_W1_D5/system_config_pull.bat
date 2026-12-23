
{
  
echo "========== SYSTEM INFORMATION =========="
system_profiler SPSoftwareDataType

echo "\n========== HARDWARE OVERVIEW =========="
system_profiler SPHardwareDataType

echo "\n========== CPU INFORMATION =========="
sysctl -n machdep.cpu.brand_string 2>/dev/null || sysctl -n hw.model

echo "\n========== CPU CORES =========="
sysctl -n hw.physicalcpu
sysctl -n hw.logicalcpu

echo "\n========== MEMORY INFORMATION =========="
system_profiler SPMemoryDataType
sysctl hw.memsize

echo "\n========== GPU INFORMATION =========="
system_profiler SPDisplaysDataType

echo "\n========== STORAGE INFORMATION =========="
df -h /

echo "\n========== DISK DETAILS =========="
diskutil info /

echo "\n========== MAC ARCHITECTURE =========="
uname -a
uname -m

echo "\n========== AVAILABLE MEMORY =========="
memory_pressure

echo "\n========== PYTHON VERSION =========="
python3 --version

echo "\n========== HOMEBREW =========="
brew --version 2>/dev/null

echo "\n========== OLLAMA STATUS =========="
ollama --version 2>/dev/null || echo "Ollama not installed"

echo "\n========== OLLAMA RUNNING MODELS =========="
ollama list 2>/dev/null || echo "No Ollama models available"

} 2>&1 | tee ~/Desktop/mac_system_info.txt
