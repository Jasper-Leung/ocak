{
  description = "Ocak, an LLM inference engine and API server with its own Vulkan kernels";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
    in
    {
      packages.${system}.default =
        nixpkgs.legacyPackages.${system}.callPackage ./packaging/package.nix
          { };

      nixosModules.default =
        { lib, ... }:
        {
          imports = [ ./packaging/module.nix ];
          services.ocak.package = lib.mkDefault self.packages.${system}.default;
        };
    };
}
