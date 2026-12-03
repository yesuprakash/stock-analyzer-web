<?php
declare(strict_types=1);

header('Content-Type: application/json; charset=UTF-8');
header('Cache-Control: no-store');

require_once __DIR__ . DIRECTORY_SEPARATOR . 'stock_analyzer_bootstrap.php';

function stock_caller_respond(array $payload, int $status = 200): void
{
    http_response_code($status);
    echo json_encode($payload, JSON_INVALID_UTF8_SUBSTITUTE | JSON_PARTIAL_OUTPUT_ON_ERROR);
    exit;
}

$action = $_GET['action'] ?? '';
if ($action === 'state') {
    stock_caller_respond(['ready' => true]);
}

if ($action !== 'start' || $_SERVER['REQUEST_METHOD'] !== 'POST') {
    stock_caller_respond(['error' => 'Unsupported request.'], 405);
}
try {
    $projectRoot = stock_analyzer_project_root();
    $script = $projectRoot . DIRECTORY_SEPARATOR . 'stock_analyzer.py';
    $pythonParts = DIRECTORY_SEPARATOR === '\\'
        ? ['venv', 'Scripts', 'python.exe']
        : ['venv', 'bin', 'python'];
    $python = $projectRoot . DIRECTORY_SEPARATOR . implode(DIRECTORY_SEPARATOR, $pythonParts);
    if (!is_file($python)) {
        throw new RuntimeException('Python virtual environment executable was not found.');
    }
    if (!function_exists('exec')) {
        throw new RuntimeException('PHP exec is disabled.');
    }

    $logDir = $projectRoot . DIRECTORY_SEPARATOR . 'logs';
    if (!is_dir($logDir) && !mkdir($logDir, 0700, true) && !is_dir($logDir)) {
        throw new RuntimeException('Unable to create the private analyzer log directory.');
    }

    $logFile = $logDir . DIRECTORY_SEPARATOR . 'web_run.log';
    if (file_put_contents($logFile, date('c') . " | Analyzer starting.\n") === false) {
        throw new RuntimeException('Unable to initialize the analyzer log.');
    }

    if (DIRECTORY_SEPARATOR === '\\') {
        $command = 'cd /d ' . escapeshellarg($projectRoot)
            . ' && ' . escapeshellarg($python) . ' ' . escapeshellarg($script)
            . ' >> ' . escapeshellarg($logFile) . ' 2>&1';
        $process = popen('start /B cmd /C "' . $command . '"', 'r');
        if ($process === false) {
            throw new RuntimeException('Unable to start the analyzer process.');
        }
        pclose($process);
        stock_caller_respond(['message' => 'Stock analyzer started.']);
    }

    $task = 'cd ' . escapeshellarg($projectRoot)
        . ' && ' . escapeshellarg($python) . ' ' . escapeshellarg($script)
        . ' >> ' . escapeshellarg($logFile) . ' 2>&1; exitCode=$?; printf "\\nANALYZER_EXIT_CODE=%s\\n" "$exitCode" >> '
        . escapeshellarg($logFile);
    $command = 'nohup sh -c ' . escapeshellarg($task) . ' >/dev/null 2>&1 </dev/null & echo $!';
    $output = [];
    $exitCode = 0;
    exec($command, $output, $exitCode);
    if ($exitCode !== 0 || !isset($output[0]) || !ctype_digit(trim($output[0]))) {
        throw new RuntimeException('Unable to start the analyzer process.');
    }
    stock_caller_respond([
        'message' => 'Stock analyzer started.',
        'process_id' => trim($output[0]),
    ]);
} catch (Throwable $error) {
    stock_caller_respond(['error' => $error->getMessage()], 500);
}
