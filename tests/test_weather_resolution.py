from unittest.mock import Mock, patch
import pytest
from amane.agent.tools import ToolError
from amane.agent.windows_tools import WeatherTool


def response(data):
    result = Mock(status_code=200)
    result.json.return_value = data
    return result


@pytest.mark.parametrize(('requested', 'returned', 'country'), [
    ('Hyderabad', 'Hyderabad', 'India'), ('Tokyo', 'Tokyo', 'Japan'),
])
def test_mismatched_provider_location_uses_verified_coordinates(requested, returned, country):
    wttr = response({'nearest_area': [{'areaName': [{'value':'Wrong City'}], 'country':[{'value':country}]}]})
    geocode = response({'results':[{'name':returned, 'country':country, 'latitude':12.0, 'longitude':77.0}]})
    forecast = response({'current': {'temperature_2m':25, 'apparent_temperature':26, 'weather_code':0,
                                      'relative_humidity_2m':50, 'wind_speed_10m':10}})
    with patch('httpx.get', side_effect=[wttr, geocode, forecast]) as get:
        result = WeatherTool().execute({'location':requested})
    assert result['location'] == f'{returned}, {country}'
    assert result['requested_location'] == requested
    assert result['source'] == 'Open-Meteo'
    assert get.call_args.kwargs['params']['latitude'] == 12.0
    assert get.call_args.kwargs['params']['longitude'] == 77.0


def test_unverified_city_does_not_return_mislabelled_weather():
    wttr = response({'nearest_area':[{'areaName':[{'value':'Wrong City'}], 'country':[{'value':'Japan'}]}]})
    geocode = response({'results':[{'name':'Different City', 'country':'Japan'}]})
    with patch('httpx.get', side_effect=[wttr, geocode]) as get:
        with pytest.raises(ToolError, match='Could not verify weather location'):
            WeatherTool().execute({'location':'Tokyo'})
    assert get.call_count == 2


def test_bengaluru_bangalore_alias_does_not_relabel_another_city():
    wttr = response({'nearest_area':[{'areaName':[{'value':'Bangalore'}], 'country':[{'value':'India'}]}],
                     'current_condition':[{'temp_C':'24'}]})
    with patch('httpx.get', return_value=wttr) as get:
        result = WeatherTool().execute({'location':'Bengaluru'})
    assert result['location'] == 'Bangalore, India'
    assert result['source'] == 'wttr.in'
    assert get.call_count == 1
