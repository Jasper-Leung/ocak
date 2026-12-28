# NixOS module: runs ocakd as a system service.
{
  config,
  lib,
  pkgs,
  utils,
  ...
}:

let
  cfg = config.services.ocak;
  stateDir = "/var/lib/ocak";
  # Every ocakd option takes a value, also the ones that are true or false.
  toArg =
    name: value: "--${name}=${if lib.isBool value then lib.boolToString value else toString value}";
in
{
  options.services.ocak = {
    enable = lib.mkEnableOption "the Ocak LLM server";

    package = lib.mkPackageOption pkgs "ocak" { };

    settings = lib.mkOption {
      type =
        with lib.types;
        attrsOf (oneOf [
          bool
          int
          str
        ]);
      default = { };
      example = {
        max-ctx = 65536;
        sleep-idle-seconds = 600;
      };
      description = ''
        Command line options of `ocakd` without the dashes, see docs/CONFIGURATION.md. They are readable by every
        user: put the API key in {option}`services.ocak.environmentFile`.
      '';
    };

    environmentFile = lib.mkOption {
      type = lib.types.nullOr lib.types.externalPath;
      default = null;
      example = "/run/secrets/ocak.env";
      description = "File with secrets such as `OCAK_API_KEY=...` and `HF_TOKEN=...`.";
    };
  };

  config = lib.mkIf cfg.enable {
    services.ocak.settings = {
      host = lib.mkDefault "127.0.0.1";
      port = lib.mkDefault 8090;
      models-dir = lib.mkDefault "${stateDir}/models";
    };

    hardware.graphics.enable = lib.mkDefault true;
    environment.systemPackages = [ cfg.package ];

    # Not DynamicUser: people copy models in by hand, and /var/lib/private is closed to them.
    users.users.ocak = {
      isSystemUser = true;
      group = "ocak";
      home = stateDir;
    };
    users.groups.ocak = { };

    systemd.services.ocakd = {
      description = "Ocak LLM server";
      wantedBy = [ "multi-user.target" ];
      after = [ "network.target" ];
      environment = {
        HOME = stateDir;
        XDG_CACHE_HOME = "/var/cache/ocak";
      };
      serviceConfig = {
        ExecStart = utils.escapeSystemdExecArgs (
          [ (lib.getExe' cfg.package "ocakd") ] ++ lib.mapAttrsToList toArg cfg.settings
        );
        EnvironmentFile = lib.mkIf (cfg.environmentFile != null) cfg.environmentFile;
        Restart = "on-failure";
        RestartSec = 3;

        User = "ocak";
        Group = "ocak";
        SupplementaryGroups = [ "render" ];
        StateDirectory = [
          "ocak"
          "ocak/models"
        ];
        CacheDirectory = "ocak";
        UMask = "0027"; # the web page saves chats next to the models

        # The system is read-only and the home folders are hidden, except for the models folder.
        ProtectSystem = "strict";
        ProtectHome = "tmpfs";
        BindPaths = [ cfg.settings.models-dir ];
        NoNewPrivileges = true;
        PrivateTmp = true;
        CapabilityBoundingSet = "";
      };
    };
  };
}
