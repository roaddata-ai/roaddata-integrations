RoadData.AI · Collision, Newport Beach
https://catalog.roaddata.ai/roads/

A real road event from our dashcam fleet, with its road-facing video and data. Faces and licence plates in the video are blurred.
Times are seconds from the start of the clip (t_s), and positions are metres east, north and up of where the car was at t_s = 0.
Places are named to the neighbourhood. Exact times and Global Positioning System (GPS) positions are available under a data licence.

newport-beach/
  road.mp4      10 seconds of road video around the impact
  routes.json   Global Navigation Satellite System (GNSS) fixes about once a second, inertial measurement unit (IMU) gyroscope
                records and the 100 Hz crash pulse (positions in metres from the clip start)
  record.json   the collision record: date, place named to the neighbourhood, conditions (weather, temperature, visibility),
                trigger time, and the crash pulse and speed measurements (peak g, pulse length and shape; speed at impact and
                for each of the 10 seconds before it, in mph)

More locations, events or formats: https://roaddata.ai/contact/?topic=road-events

Terms: free to use for internal evaluation and testing under the RoadData.AI Sample Data Evaluation Licence (sample terms). Full terms: LICENSE.txt in this download.
