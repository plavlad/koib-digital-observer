import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MOBILE_DIR = path.resolve(__dirname, "..");
const WWW_DIR = path.join(MOBILE_DIR, "www");
const VENDOR_DIR = path.join(WWW_DIR, "vendor");
const MODELS_DIR = path.join(WWW_DIR, "models");

const platform = process.argv[2];
if (platform !== "android" && platform !== "ios") {
  console.error("Usage: node scripts/prepare_native.mjs <android|ios>");
  process.exit(1);
}

function copyOnnxRuntimeAssets() {
  const ortDist = path.join(MOBILE_DIR, "node_modules", "onnxruntime-web", "dist");
  fs.mkdirSync(VENDOR_DIR, { recursive: true });
  if (!fs.existsSync(ortDist)) {
    throw new Error(`Missing onnxruntime-web dist at ${ortDist}. Run npm install first.`);
  }
  const files = fs.readdirSync(ortDist);
  for (const name of files) {
    if (
      name === "ort.wasm.min.mjs" ||
      name === "ort.min.js" ||
      name.endsWith(".wasm") ||
      (name.startsWith("ort-wasm") && name.endsWith(".mjs"))
    ) {
      fs.copyFileSync(path.join(ortDist, name), path.join(VENDOR_DIR, name));
    }
  }
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  console.log(`[mobile] Copied onnxruntime-web assets to ${VENDOR_DIR}`);
}

function runCap(args) {
  const npxBin = process.platform === "win32" ? "npx.cmd" : "npx";
  execFileSync(npxBin, ["cap", ...args], {
    cwd: MOBILE_DIR,
    stdio: "inherit",
  });
}

function patchAndroidManifest() {
  const manifestPath = path.join(
    MOBILE_DIR,
    "android",
    "app",
    "src",
    "main",
    "AndroidManifest.xml"
  );
  if (!fs.existsSync(manifestPath)) return;
  let xml = fs.readFileSync(manifestPath, "utf8");
  const perms = [];
  if (!xml.includes("android.permission.CAMERA")) {
    perms.push(
      '    <uses-permission android:name="android.permission.CAMERA" />',
      '    <uses-feature android:name="android.hardware.camera" android:required="false" />'
    );
  }
  if (!xml.includes("android.permission.INTERNET")) {
    perms.push('    <uses-permission android:name="android.permission.INTERNET" />');
  }
  if (!xml.includes("android.permission.ACCESS_NETWORK_STATE")) {
    perms.push(
      '    <uses-permission android:name="android.permission.ACCESS_NETWORK_STATE" />'
    );
  }
  if (perms.length > 0) {
    xml = xml.replace("<application", `${perms.join("\n")}\n    <application`);
  }
  if (!xml.includes("android:usesCleartextTraffic")) {
    xml = xml.replace(
      "<application",
      '<application\n        android:usesCleartextTraffic="true"'
    );
  }
  fs.writeFileSync(manifestPath, xml, "utf8");
  console.log("[mobile] Patched AndroidManifest.xml with CAMERA + LAN cleartext permissions");
}

function patchIosProject() {
  const plistPath = path.join(MOBILE_DIR, "ios", "App", "App", "Info.plist");
  if (fs.existsSync(plistPath)) {
    let plist = fs.readFileSync(plistPath, "utf8");
    if (!plist.includes("NSCameraUsageDescription")) {
      plist = plist.replace(
        "</dict>",
        "\t<key>NSCameraUsageDescription</key>\n" +
          "\t<string>Камера используется только в ОЗУ для обезличенного мониторинга зоны КОИБ без записи видео.</string>\n" +
          "</dict>"
      );
    }
    if (!plist.includes("NSLocalNetworkUsageDescription")) {
      plist = plist.replace(
        "</dict>",
        "\t<key>NSLocalNetworkUsageDescription</key>\n" +
          "\t<string>Локальная сеть используется для объединения камер КОИБ и передачи обезличенных событий на главный Хост.</string>\n" +
          "</dict>"
      );
    }
    if (!plist.includes("NSAllowsLocalNetworking")) {
      plist = plist.replace(
        "</dict>",
        "\t<key>NSAppTransportSecurity</key>\n" +
          "\t<dict>\n" +
          "\t\t<key>NSAllowsLocalNetworking</key>\n" +
          "\t\t<true/>\n" +
          "\t</dict>\n" +
          "</dict>"
      );
    }
    if (plist.includes("<string>KOIB Observer</string>")) {
      plist = plist.replace(
        "<string>KOIB Observer</string>",
        "<string>Наблюдатель КОИБ</string>"
      );
    }
    fs.writeFileSync(plistPath, plist, "utf8");
    console.log("[mobile] Patched iOS Info.plist with NSCameraUsageDescription");
  }

  const pbxPath = path.join(MOBILE_DIR, "ios", "App", "App.xcodeproj", "project.pbxproj");
  if (fs.existsSync(pbxPath)) {
    const pbx = fs.readFileSync(pbxPath, "utf8");
    const updated = pbx.replaceAll(
      "IPHONEOS_DEPLOYMENT_TARGET = 14.0;",
      "IPHONEOS_DEPLOYMENT_TARGET = 15.0;"
    );
    if (updated !== pbx) {
      fs.writeFileSync(pbxPath, updated, "utf8");
      console.log("[mobile] Updated IPHONEOS_DEPLOYMENT_TARGET to 15.0");
    }
  }
}

copyOnnxRuntimeAssets();

const platformDir = path.join(MOBILE_DIR, platform);
if (!fs.existsSync(platformDir)) {
  if (platform === "ios") {
    // Capacitor 7 CLI lowercases --packagemanager before checking === 'SPM';
    // invoke Capacitor's internal addCommand with SPM explicitly configured.
    const require = createRequire(import.meta.url);
    const { loadConfig } = require(
      path.join(MOBILE_DIR, "node_modules/@capacitor/cli/dist/config")
    );
    const { addCommand } = require(
      path.join(MOBILE_DIR, "node_modules/@capacitor/cli/dist/tasks/add")
    );
    const origCwd = process.cwd();
    process.chdir(MOBILE_DIR);
    try {
      const config = await loadConfig();
      config.ios.packageManager = Promise.resolve("SPM");
      config.cli.assets.ios.platformTemplateArchive = "ios-spm-template.tar.gz";
      config.cli.assets.ios.platformTemplateArchiveAbs = path.join(
        config.cli.assetsDirAbs,
        "ios-spm-template.tar.gz"
      );
      await addCommand(config, "ios");
    } finally {
      process.chdir(origCwd);
    }
  } else {
    runCap(["add", "android"]);
  }
}

if (platform === "android") {
  patchAndroidManifest();
} else {
  patchIosProject();
}

runCap(["sync", platform]);
