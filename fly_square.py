import asyncio
from mavsdk import System

async def run():
    drone = System()
    await drone.connect(system_address="udp://:14540")

    print("Waiting for drone to connect...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print("Drone connected!")
            break

    print("Waiting for global position...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok:
            print("Position OK!")
            break

    print("Arming...")
    await drone.action.arm()

    print("Taking off...")
    await drone.action.takeoff()
    await asyncio.sleep(5)

    print("Flying to waypoint 1...")
    await drone.action.goto_location(47.3977420, 8.5456820, 515, 0)
    await asyncio.sleep(8)

    print("Flying to waypoint 2...")
    await drone.action.goto_location(47.3980420, 8.5456820, 515, 0)
    await asyncio.sleep(8)

    print("Flying to waypoint 3...")
    await drone.action.goto_location(47.3980420, 8.5460820, 515, 0)
    await asyncio.sleep(8)

    print("Flying to waypoint 4...")
    await drone.action.goto_location(47.3977420, 8.5460820, 515, 0)
    await asyncio.sleep(8)

    print("Landing...")
    await drone.action.land()
    print("Done!")

asyncio.run(run())
