# Liftoff AI Flight Coach & Auto-Track 3D Autopilot

Прототип програмного комплексу для **Liftoff** та **Liftoff: Micro Drones**, який повністю автоматично (без інструктора, без обльоту траси й без ручного редагування мишкою):
1. Витягує траси, ворота (з точними 3D-центрами всіх 11 типів фіксованих префабів), пропси та обмежувальні стрічки (`TapeYellowBlack01`) напряму з файлів гри.
2. Зчитує реальні **3D-колайдери кімнати** (`BoxCollider`, `CapsuleCollider`, `SphereCollider`, `MeshCollider`) із Unity-сцен і кешує їх для миттєвого повторного використання.
3. Обчислює **безколізійну 3D-траєкторію** (Voxel Grid + 3D Euclidean Distance Transform + 3D A* із захистом від діагонального проколювання тонких поверхонь + ортогональне згладжування + адаптивний профіль швидкості).
4. Керує дроном через віртуальний геймпад Xbox 360 (`ViGEmBus` + `vgamepad`) у режимах **`LEVEL`** та **`ACRO`** (повний автопілот або «Педалі інструктора» зі змішуванням фізичного пульта `RM TX16S` від `0%` до `100%`).

## Встановлення (Windows)

```powershell
python -m pip install -r prototypes/liftoff_coach/requirements.txt
```

Для віртуального геймпада також потрібен драйвер **ViGEmBus** (ставиться автоматично або вручну з релізів ViGEmBus).
Якщо гра встановлена в нестандартну папку Steam, можна задати змінні середовища `LIFTOFF_STEAM_DIR` або `LIFTOFF_MICRO_STEAM_DIR`.

## Швидкий старт (Windows PowerShell)

Запускати з кореня репозиторію:

1. **Увімкнути UDP-телеметрію в Liftoff** (створює офіційний `TelemetryConfiguration.json`):
   ```powershell
   python -m prototypes.liftoff_coach setup --game micro
   ```
   *(для 5" Liftoff: `--game liftoff`, для обох одразу: `--game all`)*

2. **Універсальний запуск автопілота на будь-якій відкритій у грі трасі (`--auto`):**
   - Відкрий будь-яку трасу в `Liftoff: Micro Drones`, обери режим польоту **`ACRO`** або **`LEVEL`** (клавіша **`A`** у Micro Drones).
   - Запусти автопілот **ДО** натискання `R` (скрипт сам визначить відкриту карту з `Player.log`, витягне її 3D-колайдери й динамічно розраховуватиме швидкість на кожній ділянці траси у реальному часі):
     ```powershell
     python -m prototypes.liftoff_coach autopilot --game micro --auto --mode acro
     ```
   - Клікни у вікно гри, натисни **`R`** (скинути дрон на старт) і тисни **`F9`** для старту / паузи автопілота, не виходячи з гри!

3. **Окреме витягування та перегляд списку вбудованих трас:**
   ```powershell
   python -m prototypes.liftoff_coach list-builtin --game micro
   python -m prototypes.liftoff_coach extract-builtin --game micro --auto
   ```

4. **Аналіз чорної скриньки після польоту:**
   ```powershell
   python -m prototypes.liftoff_coach.analyze_flight
   ```
   Генерує статистику та графік `prototypes/liftoff_coach/logs/last_flight_plot.png`.
