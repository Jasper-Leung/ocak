# Ocak from this checkout. The version and the dependencies come from Cargo.toml and Cargo.lock: a release changes
# nothing here.
{
  lib,
  addDriverRunpath,
  rustPlatform,
  shaderc,
  versionCheckHook,
  vulkan-loader,
}:

rustPlatform.buildRustPackage (finalAttrs: {
  pname = "ocak";
  inherit ((lib.importTOML ../Cargo.toml).workspace.package) version;

  # Only what the build reads, so that a change to the docs does not rebuild Ocak.
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../Cargo.lock
      ../Cargo.toml
      ../crates
    ];
  };

  cargoLock.lockFile = ../Cargo.lock;

  # The profile of the release binaries (.github/workflows/release.yml).
  buildType = "dist";
  cargoBuildFlags = [ "--package=ocak-cli" ];

  # glslc, for the shaders
  nativeBuildInputs = [ shaderc ];

  # CI runs the tests. Here they would compile the workspace a second time.
  doCheck = false;

  # Ocak opens the Vulkan loader and NVIDIA's management library while it runs.
  postFixup = ''
    patchelf --add-rpath ${lib.makeLibraryPath [ vulkan-loader ]}:${addDriverRunpath.driverLink}/lib \
      $out/bin/ocak $out/bin/ocakd
  '';

  doInstallCheck = true;
  nativeInstallCheckInputs = [ versionCheckHook ];

  meta = {
    description = "LLM inference engine and API server with its own Vulkan kernels";
    homepage = "https://github.com/Mechres/ocak";
    changelog = "https://github.com/Mechres/ocak/releases/tag/v${finalAttrs.version}";
    license = lib.licenses.mit;
    maintainers = [
      {
        name = "deathraymind";
        github = "deathraymind";
      }
    ];
    mainProgram = "ocak";
    platforms = [ "x86_64-linux" ];
  };
})
