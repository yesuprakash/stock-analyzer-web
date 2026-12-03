<?php
declare(strict_types=1);

header('Content-Type: text/plain; charset=UTF-8');
header('Cache-Control: no-store');

require_once __DIR__ . DIRECTORY_SEPARATOR . 'stock_analyzer_bootstrap.php';

try {
    $projectRoot = stock_analyzer_project_root();
} catch (Throwable $error) {
    http_response_code(500);
    exit($error->getMessage());
}

$logFile = $projectRoot . DIRECTORY_SEPARATOR . 'logs' . DIRECTORY_SEPARATOR . 'web_run.log';
if (!is_file($logFile)) {
    echo 'Log file not found.';
    exit;
}

$maxBytes = 50000;
$size = filesize($logFile);
if ($size === false) {
    http_response_code(500);
    exit('Unable to inspect analyzer log.');
}

$handle = fopen($logFile, 'rb');
if ($handle === false) {
    http_response_code(500);
    exit('Unable to read analyzer log.');
}

if ($size > $maxBytes && fseek($handle, -$maxBytes, SEEK_END) !== 0) {
    fclose($handle);
    http_response_code(500);
    exit('Unable to read analyzer log.');
}
$content = fread($handle, $maxBytes);
fclose($handle);

if ($content === false) {
    http_response_code(500);
    exit('Unable to read analyzer log.');
}

echo $content;
