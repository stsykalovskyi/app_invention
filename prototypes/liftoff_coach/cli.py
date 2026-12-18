from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table

from .autopilot import VirtualAutopilotApp
from .builtin_extractor import (
    build_profile_from_builtin_race,
    build_profile_from_builtin_track,
    detect_active_track_from_log,
    load_builtin_catalog,
)
from .config import TRACKS_OUTPUT_DIR, get_game_profiles, install_telemetry_config
from .controller import ControllerParams
from .overlay import GhostSticksOverlay
from .speed_planner import DynamicSpeedPlanner
from .telemetry import UdpTelemetryReceiver
from .track_builder import (
    TrackProfile,
    extract_from_recording_xml,
    extract_from_track_xml,
    record_track_via_udp,
    render_track_preview,
    scan_liftoff_files,
)

console = Console()


def cmd_setup(args: argparse.Namespace) -> int:
    games = ["liftoff", "micro"] if args.game == "all" else [args.game]
    for g in games:
        path = install_telemetry_config(g)
        console.print(f"[green]OK[/green] Installed UDP telemetry config for [bold]{g}[/bold]: {path}")
    console.print("[cyan]Note:[/cyan] Restart Liftoff (or reset drone with R) to start UDP streaming.")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    profiles = get_game_profiles()
    games = ["liftoff", "micro"] if args.game == "all" else [args.game]
    for g in games:
        prof = profiles[g]
        found = scan_liftoff_files(prof)
        console.print(f"\n[bold cyan]{prof.title}[/bold cyan] (UDP port {prof.udp_port})")
        console.print(f"  Telemetry config: {'[green]EXISTS[/green]' if prof.telemetry_config_path.exists() else '[yellow]NOT SET[/yellow]'} ({prof.telemetry_config_path})")
        console.print(f"  Track XML files ({len(found['tracks'])}):")
        for p in found["tracks"][:20]:
            console.print(f"    - {p}")
        console.print(f"  Flight Recordings ({len(found['recordings'])}):")
        for p in found["recordings"][:20]:
            console.print(f"    - {p}")
    return 0


def cmd_test_udp(args: argparse.Namespace) -> int:
    port = get_game_profiles()[args.game].udp_port if args.port is None else args.port
    rx = UdpTelemetryReceiver(port=port)
    rx.start()
    console.print(f"[bold green]Listening for {args.game} UDP telemetry on 127.0.0.1:{port}[/bold green] (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.1)
            f = rx.get_latest()
            if f is None:
                if rx.last_error:
                    print(f"\rPacket format error (raw={rx.raw_packet_count}): {rx.last_error}   ", end="", flush=True)
                else:
                    print("\rWaiting for packets... (re-enter track from menu in Liftoff)", end="", flush=True)
            else:
                print(
                    f"\r{rx.hz:4.0f} Hz | t={f.timestamp:6.2f}s | "
                    f"Pos=({f.pos[0]:6.1f},{f.pos[1]:5.1f},{f.pos[2]:6.1f}) | "
                    f"V={f.speed:4.1f} m/s | "
                    f"Sticks T={f.sticks[0]:+.2f} Y={f.sticks[1]:+.2f} P={f.sticks[2]:+.2f} R={f.sticks[3]:+.2f}   ",
                    end="",
                    flush=True,
                )
    except KeyboardInterrupt:
        print()
    finally:
        rx.stop()
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    src_path = Path(args.input)
    if not src_path.exists():
        console.print(f"[red]File not found:[/red] {src_path}")
        return 1

    if args.mode == "recording":
        track = extract_from_recording_xml(src_path, name=args.name, smoothing=args.smoothing, v_max=args.vmax)
    else:
        track = extract_from_track_xml(src_path, name=args.name, closed_loop=not args.open_track, v_max=args.vmax)

    out_json = track.save()
    out_png = render_track_preview(track)
    console.print(f"[green]Track saved:[/green] {out_json}")
    console.print(f"[green]Preview PNG:[/green] {out_png}")
    console.print(
        f"Summary: length={track.total_length:.1f} m, samples={len(track.positions)}, "
        f"speed range={track.target_speeds.min():.1f}..{track.target_speeds.max():.1f} m/s, "
        f"closed_loop={track.closed_loop}"
    )
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    port = get_game_profiles()[args.game].udp_port if args.port is None else args.port
    is_micro = args.game == "micro"
    smoothing = (0.35 if is_micro else 1.5) if args.smoothing is None else args.smoothing
    vmax = (8.0 if is_micro else 18.0) if args.vmax is None else args.vmax
    vmin = 1.5 if is_micro else 4.0
    a_lat = 8.0 if is_micro else 18.0
    step_m = 0.20 if is_micro else 0.50
    min_dist = 0.10 if is_micro else 0.25

    track = record_track_via_udp(
        name=args.name,
        port=port,
        closed_loop=not args.open_track,
        smoothing=smoothing,
        v_min=vmin,
        v_max=vmax,
        a_lat_max=a_lat,
        step_m=step_m,
        min_pt_dist=min_dist,
    )
    out_json = track.save()
    out_png = render_track_preview(track)
    console.print(f"[green]Recorded track saved:[/green] {out_json}")
    console.print(f"[green]Preview PNG:[/green] {out_png}")
    console.print(
        f"Summary: length={track.total_length:.1f} m, samples={len(track.positions)}, "
        f"speed range={track.target_speeds.min():.1f}..{track.target_speeds.max():.1f} m/s"
    )
    return 0


def cmd_list_builtin(args: argparse.Namespace) -> int:
    tracks, races = load_builtin_catalog(args.game)
    flt = (args.filter or "").lower()

    race_table = Table(title=f"Built-in RACES ({args.game})")
    race_table.add_column("Race Name", style="cyan")
    race_table.add_column("Environment", style="green")
    race_table.add_column("Gates", justify="right")
    race_table.add_column("Track ID", style="dim")

    shown_races = 0
    for r in sorted(races.values(), key=lambda x: ((tracks[x.track_id].environment if x.track_id in tracks else ""), x.name)):
        env = tracks[r.track_id].environment if r.track_id in tracks else "?"
        if flt and flt not in r.name.lower() and flt not in env.lower():
            continue
        race_table.add_row(r.name, env, str(r.num_passages), r.track_id[:8])
        shown_races += 1

    console.print(race_table)
    console.print(f"Total matching races: [bold]{shown_races}[/bold]")

    if not args.races_only:
        bal_table = Table(title=f"Built-in BALLOON / COLLECTABLE Tracks ({args.game})")
        bal_table.add_column("Track Name", style="magenta")
        bal_table.add_column("Environment", style="green")
        bal_table.add_column("Track ID", style="dim")
        shown_bal = 0
        for t in sorted(tracks.values(), key=lambda x: (x.environment, x.name)):
            if not t.contains_collectables:
                continue
            if flt and flt not in t.name.lower() and flt not in t.environment.lower():
                continue
            bal_table.add_row(t.name, t.environment, t.track_id[:8])
            shown_bal += 1
        if shown_bal:
            console.print(bal_table)
            console.print(f"Total matching collectable tracks: [bold]{shown_bal}[/bold]")
    return 0


def cmd_extract_builtin(args: argparse.Namespace) -> int:
    is_micro = args.game == "micro"
    tracks, races = load_builtin_catalog(args.game)
    race_by_track_id = {r.track_id: r for r in races.values() if r.track_id}

    def _find_target(t_map, r_map, r_by_tid):
        tt, tr = None, None
        if args.auto:
            active = detect_active_track_from_log(args.game)
            if active is None:
                return None, None, None
            tt = t_map.get(active.track_id)
            tr = r_by_tid.get(active.track_id)
            return tt, tr, active
        q = (args.query or "").lower().strip()
        env_q = (args.env or "").lower().strip()
        if not q:
            return None, None, None
        for r in r_map.values():
            t = t_map.get(r.track_id)
            env_name = t.environment.lower() if t else ""
            if env_q and env_q not in env_name:
                continue
            if q in r.name.lower() or r.race_id.lower().startswith(q) or r.track_id.lower().startswith(q):
                if t is not None:
                    return t, r, None
        for t in t_map.values():
            if env_q and env_q not in t.environment.lower():
                continue
            if q in t.name.lower() or t.track_id.lower().startswith(q):
                return t, r_by_tid.get(t.track_id), None
        return None, None, None

    if args.auto:
        target_track, target_race, active = _find_target(tracks, races, race_by_track_id)
        if active is None:
            console.print("[red]Could not find an active track in Player.log. Enter a track in-game first.[/red]")
            return 1
        console.print(
            f"[cyan]Detected active track in Player.log:[/cyan] [bold]{active.track_name}[/bold] "
            f"(env={active.environment}, id={active.track_id})"
        )
        # Fallback: scan Addressables bundles too if track was a tutorial/DLC bundle outside resources.assets
        if target_track is None and is_micro:
            tracks, races = load_builtin_catalog(args.game, include_bundles=True)
            race_by_track_id = {r.track_id: r for r in races.values() if r.track_id}
            target_track, target_race, _ = _find_target(tracks, races, race_by_track_id)
        if target_track is None:
            console.print(f"[red]Track ID {active.track_id} not found in built-in catalog.[/red]")
            return 1
    else:
        if not (args.query or "").strip():
            console.print("[red]Provide --auto or --query \"Track Name\"[/red]")
            return 1
        target_track, target_race, _ = _find_target(tracks, races, race_by_track_id)
        if target_track is None and is_micro:
            tracks, races = load_builtin_catalog(args.game, include_bundles=True)
            race_by_track_id = {r.track_id: r for r in races.values() if r.track_id}
            target_track, target_race, _ = _find_target(tracks, races, race_by_track_id)
        if target_track is None:
            console.print(f"[red]No built-in track/race matched query='{args.query}' env='{args.env or ''}'.[/red]")
            console.print("Tip: run [bold]python -m prototypes.liftoff_coach list-builtin --game " + args.game + "[/bold]")
            return 1

    use_3d = not getattr(args, "no_3d_map", False)
    if target_race is not None:
        console.print(
            f"Extracting RACE [bold]{target_race.name}[/bold] ({target_track.environment}, "
            f"{target_race.num_passages} gates, 3D-colliders={'ON' if use_3d else 'OFF'})..."
        )
        profile = build_profile_from_builtin_race(
            target_race, target_track, is_micro=is_micro, v_max=args.vmax, game_key=args.game, use_3d_map=use_3d
        )
    else:
        console.print(
            f"Extracting TRACK [bold]{target_track.name}[/bold] ({target_track.environment}, "
            f"3D-colliders={'ON' if use_3d else 'OFF'})..."
        )
        profile = build_profile_from_builtin_track(
            target_track, is_micro=is_micro, v_max=args.vmax, game_key=args.game, use_3d_map=use_3d
        )

    if args.name:
        profile.name = args.name

    out_json = profile.save()
    out_png = render_track_preview(profile)
    console.print(f"[green]Track saved:[/green] {out_json}")
    console.print(f"[green]Preview PNG:[/green] {out_png}")
    pf = getattr(profile, "_pathfinder_result", None)
    if pf is not None:
        console.print(
            f"[cyan]3D Collision-Free A*:[/cyan] min_clearance={pf.min_clearance_m:.2f}m, "
            f"p05_clearance={pf.p05_clearance_m:.2f}m, failed_legs={pf.failed_legs}, "
            f"ribbons={len(profile.ribbons)}, xml_props={len(profile.obstacles)}"
        )
    console.print(
        f"Summary: gates/pts={len(profile.gates)}, length={profile.total_length:.1f} m, "
        f"alt={profile.positions[:,1].min():.2f}..{profile.positions[:,1].max():.2f} m, "
        f"speed={profile.target_speeds.min():.1f}..{profile.target_speeds.max():.1f} m/s, "
        f"closed_loop={profile.closed_loop}"
    )
    return 0


def cmd_autopilot(args: argparse.Namespace) -> int:
    is_micro = args.game == "micro"
    track_path: Optional[Path] = None

    if getattr(args, "auto", False):
        active = detect_active_track_from_log(args.game)
        if active is None:
            console.print("[red]Could not detect an active track in Player.log. Open a track in-game first![/red]")
            return 1
        console.print(
            f"[cyan]Auto-detected in-game track:[/cyan] [bold]{active.track_name}[/bold] "
            f"(env={active.environment})"
        )
        # Check if cached track JSON already exists for this exact track_id / name
        from .track_builder import _safe_filename
        expected_name = f"{active.environment}_{active.track_name}"
        candidate = TRACKS_OUTPUT_DIR / f"{_safe_filename(expected_name)}.json"
        if candidate.exists() and not getattr(args, "reextract", False):
            track_path = candidate
            console.print(f"[green]Using cached 3D track:[/green] {track_path.name}")
        else:
            console.print("[yellow]Track not extracted yet — extracting 3D room colliders + A* automatically...[/yellow]")
            tracks, races = load_builtin_catalog(args.game)
            race_by_tid = {r.track_id: r for r in races.values() if r.track_id}
            t_rec = tracks.get(active.track_id)
            r_rec = race_by_tid.get(active.track_id)
            if t_rec is None and is_micro:
                tracks, races = load_builtin_catalog(args.game, include_bundles=True)
                race_by_tid = {r.track_id: r for r in races.values() if r.track_id}
                t_rec = tracks.get(active.track_id)
                r_rec = race_by_tid.get(active.track_id)
            if t_rec is None:
                console.print(f"[red]Track ID {active.track_id} not found in built-in catalog.[/red]")
                return 1
            if r_rec is not None:
                profile = build_profile_from_builtin_race(r_rec, t_rec, is_micro=is_micro, game_key=args.game, use_3d_map=True)
            else:
                profile = build_profile_from_builtin_track(t_rec, is_micro=is_micro, game_key=args.game, use_3d_map=True)
            track_path = profile.save()
            png = render_track_preview(profile)
            pf = getattr(profile, "_pathfinder_result", None)
            if pf is not None:
                console.print(
                    f"[cyan]3D A* ready:[/cyan] len={profile.total_length:.1f}m, "
                    f"alt={profile.positions[:,1].min():.2f}..{profile.positions[:,1].max():.2f}m, "
                    f"min_clr={pf.min_clearance_m:.2f}m, failed_legs={pf.failed_legs} | preview={png.name}"
                )
    else:
        if not args.track:
            console.print("[red]Provide either --auto or --track <file.json>[/red]")
            return 1
        track_path = Path(args.track)
        if not track_path.exists():
            candidate = TRACKS_OUTPUT_DIR / args.track
            if candidate.exists():
                track_path = candidate
            else:
                console.print(f"[red]Track JSON not found:[/red] {args.track}")
                return 1

    track = TrackProfile.load(track_path)
    # Safety check: warn loudly if loaded JSON belongs to a different environment than currently open in-game!
    active_chk = detect_active_track_from_log(args.game)
    if active_chk is not None and active_chk.environment.lower() != track.environment.lower():
        console.print(
            f"[bold red]WARNING:[/bold red] In-game map is [bold]{active_chk.environment} / {active_chk.track_name}[/bold], "
            f"but loaded track is [bold]{track.environment} / {track.name}[/bold]! "
            f"Use [cyan]--auto[/cyan] to always match the open map!"
        )
    port = get_game_profiles()[args.game].udp_port if args.port is None else args.port
    hover = (0.52 if is_micro else 0.32) if args.hover is None else args.hover
    track_min_y = float(track.positions[:, 1].min()) if len(track.positions) else 0.45
    if track_min_y >= 0.65 and is_micro:
        # Elevated floor map (e.g. Mezzanine at Y=2.76m): protect drone just below lowest spline point
        min_alt_eff = track_min_y - 0.16
    elif track_min_y >= 0.0:
        min_alt_eff = (
            min(0.24, max(0.18, track_min_y - 0.04))
            if is_micro
            else min(0.85, max(0.50, track_min_y - 0.15))
        )
    else:
        # Support negative-Y maps (e.g. Sealand ocean Y=-1.4m, basements) without clamping above gates!
        min_alt_eff = track_min_y - (0.20 if is_micro else 0.50)
    params = ControllerParams(
        flight_mode=args.mode,
        speed_scale=args.speed,
        assist_level=args.assist,
        hover_throttle=hover,
        lookahead_sec=0.28 if is_micro else 0.50,
        kp_pos=1.6 if is_micro else 1.2,
        kp_cte=2.6 if is_micro else 1.6,
        kv_vel=1.85 if is_micro else 1.3,
        curvature_ff=0.45,
        kp_alt=2.3 if is_micro else 2.0,
        kv_alt=3.2 if is_micro else 2.8,
        min_alt_m=min_alt_eff,
        min_lookahead_m=0.55 if is_micro else 2.8,
        max_lookahead_m=2.2 if is_micro else 14.0,
        max_tilt_deg=42.0 if is_micro else 48.0,
        k_angle_dps=4.5 if is_micro else 5.0,
        k_yaw_dps=2.6 if is_micro else 2.4,
        max_rate_dps=180.0 if is_micro else 240.0,
        max_yaw_dps=140.0 if is_micro else 180.0,
        angle_deadzone_deg=0.0,
    )
    speed_planner = DynamicSpeedPlanner.create_default(track, is_micro=is_micro)
    speed_desc = "AUTO (dynamic)" if args.speed >= 0.999 else f"AUTO (pace {int(args.speed * 100)}%)"
    console.print(
        f"[bold green]Starting Configurable Autopilot[/bold green] on '{track.name}' "
        f"(mode={args.mode}, assist={int(args.assist*100)}%, speed={speed_desc}, UDP {port})"
    )
    app = VirtualAutopilotApp(track=track, port=port, params=params, speed_planner=speed_planner)
    app.run()
    return 0


def cmd_coach(args: argparse.Namespace) -> int:
    track_path = Path(args.track)
    if not track_path.exists():
        candidate = TRACKS_OUTPUT_DIR / args.track
        if candidate.exists():
            track_path = candidate
        else:
            console.print(f"[red]Track JSON not found:[/red] {args.track}")
            return 1

    track = TrackProfile.load(track_path)
    port = get_game_profiles()[args.game].udp_port if args.port is None else args.port
    is_micro = args.game == "micro"
    hover = (0.25 if is_micro else 0.28) if args.hover is None else args.hover
    params = ControllerParams(
        flight_mode=args.mode,
        speed_scale=args.speed,
        hover_throttle=hover,
        min_lookahead_m=1.4 if is_micro else 3.0,
        max_lookahead_m=6.0 if is_micro else 14.0,
        max_tilt_deg=26.0 if is_micro else 40.0,
        max_rate_dps=80.0 if is_micro else 110.0,
        angle_deadzone_deg=2.5,
    )
    console.print(f"[bold cyan]Starting Ghost-Sticks Overlay[/bold cyan] on track '{track.name}' (UDP {port})")
    overlay = GhostSticksOverlay(track=track, port=port, params=params)
    overlay.run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="liftoff_coach", description="Liftoff & Micro Drones Track Automator + AI Flight Coach")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="Install TelemetryConfiguration.json for Liftoff / Micro Drones")
    p_setup.add_argument("--game", choices=["liftoff", "micro", "all"], default="liftoff")
    p_setup.set_defaults(func=cmd_setup)

    p_scan = sub.add_parser("scan", help="Scan local Liftoff track XMLs and flight recordings")
    p_scan.add_argument("--game", choices=["liftoff", "micro", "all"], default="all")
    p_scan.set_defaults(func=cmd_scan)

    p_udp = sub.add_parser("test-udp", help="Inspect live Liftoff UDP telemetry packets")
    p_udp.add_argument("--game", choices=["liftoff", "micro"], default="liftoff")
    p_udp.add_argument("--port", type=int, default=None)
    p_udp.set_defaults(func=cmd_test_udp)

    p_ext = sub.add_parser("extract", help="Extract track spline JSON + 3D preview from XML track or recording")
    p_ext.add_argument("input", help="Path to .track XML or Liftoff recording .xml")
    p_ext.add_argument("--mode", choices=["track", "recording"], default="track")
    p_ext.add_argument("--name", default=None)
    p_ext.add_argument("--smoothing", type=float, default=1.5)
    p_ext.add_argument("--vmax", type=float, default=20.0)
    p_ext.add_argument("--open-track", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    p_rec = sub.add_parser("record", help="Record a new track via live Liftoff UDP (calm Horizon/Level lap)")
    p_rec.add_argument("--name", required=True, help="Name for the saved track")
    p_rec.add_argument("--game", choices=["liftoff", "micro"], default="liftoff")
    p_rec.add_argument("--port", type=int, default=None)
    p_rec.add_argument("--smoothing", type=float, default=None)
    p_rec.add_argument("--vmax", type=float, default=None)
    p_rec.add_argument("--open-track", action="store_true")
    p_rec.set_defaults(func=cmd_record)

    p_lb = sub.add_parser("list-builtin", help="List all built-in races & balloon tracks directly from game assets")
    p_lb.add_argument("--game", choices=["liftoff", "micro"], default="micro")
    p_lb.add_argument("--filter", default=None, help="Filter by track name or environment")
    p_lb.add_argument("--races-only", action="store_true")
    p_lb.set_defaults(func=cmd_list_builtin)

    p_eb = sub.add_parser("extract-builtin", help="Automatically extract a built-in track directly from game files (no flying!)")
    p_eb.add_argument("--game", choices=["liftoff", "micro"], default="micro")
    p_eb.add_argument("--auto", action="store_true", help="Auto-detect currently open track from Player.log")
    p_eb.add_argument("--query", default=None, help="Track/Race name or UUID prefix (e.g. '01 - Peace Talks')")
    p_eb.add_argument("--env", default=None, help="Optional environment filter (e.g. 'TinyHouse_Night')")
    p_eb.add_argument("--name", default=None, help="Custom output track name")
    p_eb.add_argument("--vmax", type=float, default=None)
    p_eb.add_argument("--no-3d-map", action="store_true", help="Skip 3D Unity room collider A* pathfinding")
    p_eb.set_defaults(func=cmd_extract_builtin)

    p_auto = sub.add_parser("autopilot", help="Launch Stage 2 configurable autopilot + Instructor Pedals (ViGEmBus/vgamepad)")
    p_auto.add_argument("--track", default=None, help="Path or filename in tracks/ of saved track JSON (or use --auto!)")
    p_auto.add_argument("--auto", action="store_true", help="Auto-detect open map from Player.log, extract 3D path if needed, and launch!")
    p_auto.add_argument("--reextract", action="store_true", help="Force re-extraction of 3D path when using --auto")
    p_auto.add_argument("--game", choices=["liftoff", "micro"], default="micro")
    p_auto.add_argument("--port", type=int, default=None)
    p_auto.add_argument("--mode", choices=["acro", "level"], default="level", help="Match Liftoff flight mode")
    p_auto.add_argument("--assist", type=float, default=1.0, help="Autopilot mix 0.0 (manual) .. 1.0 (full autopilot)")
    p_auto.add_argument("--speed", type=float, default=1.0, help="Dynamic speed pace ceiling 0.2..1.0 (default: 1.0 = full AUTO)")
    p_auto.add_argument("--hover", type=float, default=None)
    p_auto.set_defaults(func=cmd_autopilot)

    p_coach = sub.add_parser("coach", help="Launch translucent Ghost-Sticks HUD overlay over Liftoff")
    p_coach.add_argument("--track", required=True, help="Path or filename in tracks/ of saved track JSON")
    p_coach.add_argument("--game", choices=["liftoff", "micro"], default="liftoff")
    p_coach.add_argument("--port", type=int, default=None)
    p_coach.add_argument("--speed", type=float, default=0.35, help="Initial pace multiplier 0.2..1.0")
    p_coach.add_argument("--mode", choices=["acro", "level"], default="acro", help="Match Liftoff flight mode (acro or level)")
    p_coach.add_argument("--hover", type=float, default=None, help="Drone hover throttle (auto: 0.30 for 5\", 0.42 for micro)")
    p_coach.set_defaults(func=cmd_coach)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
