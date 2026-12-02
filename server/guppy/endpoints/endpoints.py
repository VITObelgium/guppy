# coding: utf-8

import logging
import math
import os
import sqlite3
import time
import gzip
from collections.abc import Iterator
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from fastapi import status
from fastapi.responses import Response, ORJSONResponse
from joblib import Parallel, delayed
from osgeo import gdal
from pyproj import Transformer
from rasterio.features import dataset_features
from rasterio.windows import from_bounds
from rio_tiler.io import Reader
from shapely import union_all, wkt
from shapely.geometry import box, MultiLineString, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform
from sqlalchemy import text
from sqlalchemy.orm import Session

from guppy.config import config as cfg
from guppy.db import models as m
from guppy.db import schemas as s
from guppy.endpoints.endpoint_utils import get_overview_factor, create_stats_response, _extract_area_from_dataset, _extract_shape_mask_from_dataset, _decode, sample_coordinates_window, \
    create_quantile_response, sample_coordinates, _calculate_classification_polygon_method, create_stats_response_polygon
from guppy.endpoints.tile_utils import latlon_to_tilexy, get_tile_data, pbf_to_geodataframe

logger = logging.getLogger(__name__)


def _is_valid_band(src, band: int) -> bool:
    return isinstance(band, int) and 1 <= band <= src.count


def _get_nodata_for_band(src, band: int):
    if src.nodatavals and len(src.nodatavals) >= band and src.nodatavals[band - 1] is not None:
        return src.nodatavals[band - 1]
    return src.nodata


def healthcheck(db: Session):
    db.execute(text('SELECT 1'))
    return 'OK'


def get_stats_for_bbox(db: Session, layer_name: str, bbox_left: float, bbox_bottom: float, bbox_right: float, bbox_top: float, native: bool, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        bbox_values = (bbox_left, bbox_bottom, bbox_right, bbox_top)
        if os.path.exists(path) and all(value is not None for value in bbox_values):
            with rasterio.open(path) as src:
                target_crs = src.crs
            transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
            bbox_left, bbox_bottom, bbox_right, bbox_top = transformer.transform_bounds(
                bbox_left, bbox_bottom, bbox_right, bbox_top, densify_pts=21)
            overview_factor, overview_bin = get_overview_factor((bbox_left, bbox_bottom, bbox_right, bbox_top), native, path)
            with rasterio.open(path, overview_level=overview_factor) as src:
                if not _is_valid_band(src, band):
                    return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                bb_input = box(bbox_left, bbox_bottom, bbox_right, bbox_top)
                bb_raster = box(src.bounds[0], src.bounds[1], src.bounds[2], src.bounds[3])
                intersection = bb_input.intersection(bb_raster)
                if not intersection.is_empty:
                    window = from_bounds(intersection.bounds[0], intersection.bounds[1], intersection.bounds[2], intersection.bounds[3], src.transform).round_offsets()
                    if layer_model.is_rgb:
                        data = src.read(window=window, )
                        rst = _decode(data)
                    else:
                        rst = src.read(band, window=window, )
                    if rst.size != 0:
                        nodata = _get_nodata_for_band(src, band)
                        if nodata is not None and not (isinstance(nodata, (float, np.floating)) and np.isnan(nodata)):
                            non_nodata_count = np.count_nonzero((rst != nodata) & ~np.isnan(rst)) if np.issubdtype(rst.dtype, np.floating) else np.count_nonzero(rst != nodata)
                        else:
                            non_nodata_count = np.count_nonzero(~np.isnan(rst)) if np.issubdtype(rst.dtype, np.floating) else rst.size
                        if non_nodata_count < 50:
                            logger.info("fallback to polygon method for small raster in stats")
                            response = create_stats_response_polygon(path, bb_input, layer_model, overview_factor=None, layer_name=layer_model.layer_name, band=band)
                        else:
                            response = create_stats_response(rst, np.zeros_like(rst).astype(bool), nodata, f'bbox stats. Overview level: {overview_factor}, {overview_bin} scale',
                                                             layer_name=layer_model.layer_name)
                        logger.info(f'get_stats_for_bbox 200 {time.time() - t}')
                        return response
        logger.warning(f'file not found {path} or bbox empty')
        logger.info(f'get_stats_for_bbox 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_stats_for_bbox 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_min_max_for_layer(layer_name: str, db: Session, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path: str = str(layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path)
        if os.path.exists(path):
            with rasterio.open(path) as src:
                if not _is_valid_band(src, band):
                    return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
            min_val = None
            max_val = None
            with Reader(path) as reader:
                stats_by_band = reader.statistics()
                band_stats = stats_by_band.get(f"b{band}") if stats_by_band else None
                if band_stats is None and stats_by_band:
                    band_stats = next(iter(stats_by_band.values()))
                if band_stats is not None:
                    min_val = band_stats.min
                    max_val = band_stats.max

            # If stats are not immediately available, compute/persist and retry once.
            if min_val is None or max_val is None:
                gdal.Info(path, computeMinMax=True, stats=True)
                with Reader(path) as reader:
                    stats_by_band = reader.statistics()
                    band_stats = stats_by_band.get(f"b{band}") if stats_by_band else None
                    if band_stats is None and stats_by_band:
                        band_stats = next(iter(stats_by_band.values()))
                    if band_stats is not None:
                        min_val = band_stats.min
                        max_val = band_stats.max

            if min_val is not None and max_val is not None:
                response = s.MinMaxResponse(type='min max', layer_name=layer_name, min=float(min_val), max=float(max_val))
                logger.info(f'get_min_max_for_bbox 200 {time.time() - t}')
                return response
        logger.warning(f'file not found {path} or no statistics available')
        logger.info(f'get_min_max_for_bbox 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_min_max_for_bbox 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_data_for_wkt(db: Session, layer_name: str, body: s.GeometryBody, all_touched: bool = False, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if os.path.exists(path) and body:
            geom = wkt.loads(body.geometry)
            with rasterio.open(path) as src:
                target_srs = src.crs.to_epsg()
            if geom.is_valid:
                geom = transform(Transformer.from_crs(body.srs if body.srs else "EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, geom)
                if geom.is_valid:
                    with rasterio.open(path) as src:
                        if not _is_valid_band(src, band):
                            return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        if geom.area / (src.res[0] * src.res[1]) > cfg.guppy.size_limit:
                            return Response(content=f'geometry area too large ({geom.area}m². allowed <={cfg.guppy.size_limit * (src.res[0] * src.res[1])}m²)',
                                            status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        try:
                            rst, _ = _extract_area_from_dataset(src, [geom], crop=True, all_touched=all_touched, is_rgb=layer_model.is_rgb, band=band)
                            if layer_model.is_rgb:
                                rst = _decode(rst)
                            # remove nodata values outside of geom
                            shape_mask = _extract_shape_mask_from_dataset(src, [geom], crop=True, all_touched=all_touched)
                            rst = np.where(~shape_mask, rst, None)
                        except ValueError as e:
                            return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                    if rst.size != 0:
                        response = s.DataResponse(type='raw data', data=rst.tolist())
                        logger.info(f'get_data_for_wkt 200 {time.time() - t}')
                        return response
            logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
            return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
        logger.warning(f'file not found {path}')
        logger.info(f'get_data_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_data_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_stats_for_wkt(db: Session, layer_name: str, body: s.GeometryBody, native: bool, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if path and os.path.exists(path) and body:
            geom = wkt.loads(body.geometry)
            with rasterio.open(path) as src:
                target_srs = src.crs.to_epsg()
            if geom.is_valid:
                geom = transform(Transformer.from_crs(body.srs if body.srs else "EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, geom)
                if geom.is_valid:
                    overview_factor, overview_bin = get_overview_factor(geom.bounds, native, path)
                    with rasterio.open(path, overview_level=overview_factor) as src:
                        if not _is_valid_band(src, band):
                            return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        try:
                            rst, _ = _extract_area_from_dataset(src, [geom], crop=True, is_rgb=layer_model.is_rgb, band=band)
                            if layer_model.is_rgb:
                                rst = _decode(rst)
                            shape_mask = _extract_shape_mask_from_dataset(src, [geom], crop=True)
                        except ValueError as e:
                            return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                    if rst.size != 0:
                        nodata = _get_nodata_for_band(src, band)
                        if shape_mask[shape_mask == 0].size < 50:
                            logger.info("fallback to polygon method for small raster in stats")
                            response = create_stats_response_polygon(path, geom, layer_model, overview_factor, layer_name=layer_model.layer_name, band=band)
                        else:
                            response = create_stats_response(rst, shape_mask, nodata,
                                                             type=f'stats wkt. Overview level: {overview_factor}, {overview_bin} scale',
                                                             layer_name=layer_model.layer_name)
                        logger.info(f'get_stats_for_wkt 200 {time.time() - t}')
                        return response
            logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
            return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
        logger.warning(f'file not found {path}')
        logger.info(f'get_stats_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_stats_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_stats_for_model(layer_model, native, geom, srs, band: int = 1):
    """
    Get the statistics for a given model.

    Args:
        layer_model: The layer model containing the file path.
        native: The native coordinate system of the model.
        geom: The geometry for which to extract statistics.
        srs: The target coordinate system for the geometry.

    Returns:
        The statistics response if successful, otherwise None.
    """
    t = time.time()
    path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
    if os.path.exists(path) and geom:
        with rasterio.open(path) as src:
            target_srs = src.crs.to_epsg()
        if geom.is_valid:
            geom = transform(Transformer.from_crs(srs, f"EPSG:{target_srs}", always_xy=True).transform, geom)
            if geom.is_valid:
                overview_factor, overview_bin = get_overview_factor(geom.bounds, native, path)
                with rasterio.open(path, overview_level=overview_factor) as src:
                    if not _is_valid_band(src, band):
                        return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                    try:
                        rst, _ = _extract_area_from_dataset(src, [geom], crop=True, is_rgb=layer_model.is_rgb, band=band)
                        if layer_model.is_rgb:
                            rst = _decode(rst)
                        shape_mask = _extract_shape_mask_from_dataset(src, [geom], crop=True)
                    except ValueError as e:
                        return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                if rst.size != 0:
                    nodata = _get_nodata_for_band(src, band)
                    return create_stats_response(rst, shape_mask, nodata,
                                                 type=f'stats wkt. Overview level: {overview_factor}, {overview_bin} scale',
                                                 layer_name=layer_model.layer_name
                                                 )
        logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
        return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
    logger.warning(f'file not found {path}')
    return None


def get_stats_for_wkt_list(db: Session, body: s.GeometryBodyList, native: bool, band: int = 1):
    """
    Args:
        db: The database session object.
        body: An instance of s.GeometryBodyList containing the list of layer names and the geometry in Well-Known Text (WKT) format.
        native: A boolean indicating whether to use native database functions for calculating statistics.

    Returns:
        If the layer metadata is found in the database, returns a list of statistics calculated for each layer in the body. If no statistics are found, returns a HTTP 204 response. If the
    * layer metadata is not found, returns a HTTP 404 response.
    """
    t = time.time()
    layer_models = db.query(m.LayerMetadata).filter(m.LayerMetadata.layer_name.in_(body.layer_names)).all()
    if layer_models:
        geom = wkt.loads(body.geometry)
        srs = body.srs if body.srs else "EPSG:4326"
        result = Parallel(n_jobs=-1, prefer='threads')(delayed(get_stats_for_model)(layer_model, native, geom, srs, band) for layer_model in layer_models)
        if result:
            logger.info(f'get_stats_for_wkt_list 200 {time.time() - t}')
            return result
        logger.info(f'get_stats_for_wkt_list 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_stats_for_wkt_list 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_line_data_for_wkt(db: Session, layer_name: str, body: s.LineGeometryBody, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if os.path.exists(path) and body:
            line = wkt.loads(body.geometry)
            with rasterio.open(path) as src:
                target_srs = src.crs.to_epsg()
            if line.is_valid:
                line = transform(Transformer.from_crs(body.srs if body.srs else "EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, line)
                if line.is_valid:
                    distances = np.linspace(0, line.length, body.number_of_points)
                    points = [line.interpolate(distance) for distance in distances]
                    coords = [(point.x, point.y) for point in points]
                    if line.is_valid:
                        result = []
                        with rasterio.open(path) as src:
                            if not _is_valid_band(src, band):
                                return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                            for v in src.sample(coords, indexes=band):
                                result.append(v[0])
                        response = s.LineDataResponse(type='line data', data=result)
                        logger.info(f'get_line_data_for_wkt 200 {time.time() - t}')
                        return response
            logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
            return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
        logger.warning(f'file not found {path}')
        logger.info(f'get_line_data_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_line_data_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_line_data_list_for_wkt(db: Session, body: s.LineGeometryListBody, band: int = 1):
    t = time.time()
    layer_models = db.query(m.LayerMetadata).filter(m.LayerMetadata.layer_name.in_(body.layer_names)).all()
    coords = {}
    if layer_models:
        line = wkt.loads(body.geometry)
        if line.is_valid:
            line = transform(Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform, line)
            if line.is_valid:
                distances = np.linspace(0, line.length, body.number_of_points)
                points = [line.interpolate(distance) for distance in distances]
                coords['1'] = [(point.x, point.y) for point in points]
        if coords:
            logger.info(f'get_line_data_list_for_wkt pre sample {time.time() - t}')
            # result = sample_coordinates_window(coords, layer_models, line.bounds)
            result = Parallel(n_jobs=-1, prefer='threads')(delayed(sample_coordinates)(coords['1'], layer_model.file_path, layer_model.layer_name, band) for layer_model in layer_models)
            if result:
                logger.info(f'get_line_data_list_for_wkt 200 {time.time() - t}')
                return ORJSONResponse(content=result)
        logger.info(f'get_line_data_list_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_line_data_list_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_multi_line_data_list_for_wkt(db: Session, body: s.MultiLineGeometryListBody, band: int = 1):
    t = time.time()
    layer_models = db.query(m.LayerMetadata).filter(m.LayerMetadata.layer_name.in_(body.layer_names)).all()
    coords_list = {}
    result_per_line = []
    epsg_lines = []
    if layer_models:
        lines = [wkt.loads(line) for line in body.geometry]
        for line in lines:
            if line.is_valid:
                line = transform(Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform, line)
                if line.is_valid:
                    distances = np.linspace(0, line.length, body.number_of_points)
                    points = [line.interpolate(distance) for distance in distances]
                    coords_list[line] = [(point.x, point.y) for point in points]
                    epsg_lines.append(line)
        if coords_list:
            logger.info(f'get_multi_line_data_list_for_wkt pre sample {time.time() - t}')
            result = sample_coordinates_window(coords_list, layer_models, MultiLineString(epsg_lines).bounds, body.round_val, band=band)
            start_data = 0
            end_data = body.number_of_points
            for line in body.geometry:
                datalist = []
                for r in result:
                    datalist.append({'layerName': r['layerName'], 'data': r['data'][start_data:end_data]})
                result_per_line.append({'key': line, 'lineData': datalist})
                start_data += body.number_of_points
                end_data += body.number_of_points

            if result_per_line:
                logger.info(f'get_multi_line_data_list_for_wkt 200 {time.time() - t}')
                return ORJSONResponse(content=result_per_line)
        logger.info(f'get_multi_line_data_list_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_multi_line_data_list_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_point_value_from_layer(db: Session, layer_name: str, x: float, y: float, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    is_raster = not layer_model.is_mbtile or layer_model.data_path != None
    if layer_model and is_raster:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if os.path.exists(path) and x and y:
            with rasterio.open(path) as src:
                if not _is_valid_band(src, band):
                    return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                nodata = _get_nodata_for_band(src, band)
                target_srs = src.crs.to_epsg()
                transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{target_srs}", always_xy=True)
                x_, y_ = transformer.transform(x, y)
                for v in src.sample([(x_, y_)], indexes=band):
                    logger.info(f'get_point_value_from_raster 200 {time.time() - t}')
                    return s.PointResponse(type='point value', layer_name=layer_name, value=None if math.isclose(float(v[0]), nodata) else float(v[0]))
        logger.warning(f'file not found {path}')
    elif layer_model and layer_model.is_mbtile:
        path = layer_model.file_path
        if os.path.exists(path) and x and y:
            tile_z, tile_x, tile_y = latlon_to_tilexy(x, y, 14)
            tile = get_tile_data(layer_name=layer_name, mb_file=path, z=tile_z, x=tile_x, y=tile_y)
            tile_df = pbf_to_geodataframe(tile, tile_x, tile_y, tile_z)
            # get the value of the point
            point = wkt.loads(f'POINT ({x} {y})')
            values = tile_df[tile_df.intersects(point)]
            values["geometry"] = values.geometry.to_wkt()
            if not values.empty:
                result = {'type': 'point value', 'layer_name': layer_name, 'value': values.to_dict(orient='records')[0]}
                logger.info(f'get_point_value_from_raster 200 {time.time() - t}')
                return result
        logger.warning(f'file not found {path}')
    logger.info(f'get_point_value_from_raster 204 {time.time() - t}')
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def get_layer_mapping(db, layer_name):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        logger.info(f'get_layer_mapping 200 {time.time() - t}')
        return layer_model
    logger.info(f'get_layer_mapping 204 {time.time() - t}')
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def get_layers_mapping(db, limit=100, offset=0, filter: str = None):
    t = time.time()
    query = db.query(m.LayerMetadata)
    if filter:
        query = query.filter(text(filter))
    query = query.order_by(m.LayerMetadata.layer_name).limit(limit).offset(offset)
    layer_model = query.all()
    if layer_model:
        logger.info(f'get_layers_mapping 200 {time.time() - t}')
        return layer_model
    logger.info(f'get_layers_mapping 204 {time.time() - t}')
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def get_line_object_list_for_wkt(db: Session, layer_name: str, body: s.LineObjectGeometryBody):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    line_points_df = None
    if layer_model:
        if body.geometry:
            line = wkt.loads(body.geometry)
            if line.is_valid:
                line = transform(Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform, line)
                if line.is_valid:
                    distances = np.linspace(0, line.length, body.number_of_points)
                    points = [line.interpolate(distance) for distance in distances]
                    line_points_df = gpd.GeoDataFrame(crs='epsg:3857', geometry=points)
        if layer_model.file_path.endswith('.pkl'):
            input_file_df = pd.read_pickle(layer_model.file_path)
        else:

            input_file_df = gpd.read_file(layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path)
        input_file_df.to_crs(crs='epsg:3857', inplace=True)
        input_file_df = input_file_df[~pd.isna(input_file_df.geometry)]
        input_file_df = input_file_df[~input_file_df.is_empty]
        if line_points_df is not None:
            result_df = gpd.sjoin_nearest(input_file_df, line_points_df, max_distance=int(body.distance), distance_col='join_dist')
            result_df = result_df.loc[result_df.groupby(['index_right', 'modeleenheid'])['join_dist'].idxmin()]  # keep closest
            result_df = result_df.astype(object).fillna('')
            result_df = result_df.to_wkt()
            result_df = pd.DataFrame(result_df)
            result = result_df.to_dict(orient='records')
        else:
            input_file_df = input_file_df.astype(object).fillna('')
            input_file_df = input_file_df.to_wkt()
            result_df = pd.DataFrame(input_file_df)
            result = result_df.to_dict(orient='records')
        if result:
            logger.info(f'get_line_object_list_for_wkt 200 {time.time() - t}')
            return ORJSONResponse(result)
        logger.info(f'get_line_object_list_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_line_object_list_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_classification_for_wkt(db: Session, layer_name: str, body: s.GeometryBody, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if os.path.exists(path) and body:
            geom = wkt.loads(body.geometry)
            with rasterio.open(path) as src:
                target_srs = src.crs.to_epsg()
            if geom.is_valid:
                geom = transform(Transformer.from_crs(body.srs if body.srs else "EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, geom)
                if geom.is_valid:
                    with rasterio.open(path) as src:
                        if not _is_valid_band(src, band):
                            return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        if geom.area / (src.res[0] * src.res[1]) > cfg.guppy.size_limit:
                            return Response(content=f'geometry area too large ({geom.area}m². allowed <={cfg.guppy.size_limit * (src.res[0] * src.res[1])}m²)',
                                            status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        try:
                            rst, crop_transfrom = _extract_area_from_dataset(src, [geom], crop=True, is_rgb=layer_model.is_rgb, band=band)
                            if layer_model.is_rgb:
                                rst = _decode(rst)
                            shape_mask = _extract_shape_mask_from_dataset(src, [geom], crop=True)
                        except ValueError as e:
                            return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                    if rst.size != 0:
                        if shape_mask[shape_mask == 0].size < 50:
                            with rasterio.open(path) as src:
                                if not _is_valid_band(src, band):
                                    return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                                rst, crop_transfrom = _extract_area_from_dataset(src, [geom], crop=True, all_touched=True, is_rgb=layer_model.is_rgb, band=band)
                                if layer_model.is_rgb:
                                    rst = _decode(rst)
                                shape_mask = _extract_shape_mask_from_dataset(src, [geom], all_touched=True, crop=True)
                            response = _calculate_classification_polygon_method(rst, shape_mask, geom, src, crop_transfrom)
                            if not response.data:
                                return Response(content='no data found', status_code=status.HTTP_204_NO_CONTENT)
                        else:
                            mask_value = -999999999999
                            if rst.dtype == np.int32:
                                mask_value = -2147483647
                            values, counts = np.unique(np.where(shape_mask == 0, rst, mask_value), return_counts=True)
                            result_classes = []
                            total_count = sum([c for v, c in zip(values, counts) if v != mask_value])
                            for v, c in zip(values, counts):
                                if v != mask_value:
                                    result_classes.append(s.ClassificationEntry(value=v, count=c, percentage=c / total_count * 100))
                            if result_classes:
                                response = s.ClassificationResult(type='classification', data=result_classes)
                            else:
                                return Response(content='no data found', status_code=status.HTTP_204_NO_CONTENT)
                        logger.info(f'classification_for_wkt 200 {time.time() - t}')
                        return response
            logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
            return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
        logger.warning(f'file not found {path}')
    logger.info(f'classification_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_combine_layers(db: Session, body: s.CombineLayersGeometryBody):
    t = time.time()
    for layer_item in body.layer_list:
        geom = wkt.loads(body.geometry)
        layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_item.layer_name).first()
        if layer_model:
            path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
            if os.path.exists(path) and body:
                with rasterio.open(path) as src:
                    target_srs = src.crs.to_epsg()
                if geom.is_valid:
                    geom = transform(Transformer.from_crs("EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, geom)
                    if geom.is_valid:
                        with rasterio.open(path) as src:
                            band = layer_item.band if layer_item.band else 1
                            if not _is_valid_band(src, band):
                                return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                            if geom.area / (src.res[0] * src.res[1]) > cfg.guppy.size_limit:
                                return Response(content=f'geometry area too large ({geom.area}m². allowed <={cfg.guppy.size_limit * (src.res[0] * src.res[1])}m²)',
                                                status_code=status.HTTP_406_NOT_ACCEPTABLE)
                            try:
                                rst, _ = _extract_area_from_dataset(src, [geom], crop=True, is_rgb=layer_model.is_rgb, band=band)
                                if layer_model.is_rgb:
                                    rst = _decode(rst)
                            except ValueError as e:
                                return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        if rst.size != 0:
                            response = s.DataResponse(type='raw data', data=rst.tolist())
                            logger.info(f'get_combine_layers 200 {time.time() - t}')
                            return response

                logger.info(f'get_combine_layers 406 invalid geometry {time.time() - t}')
                return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
            logger.warning(f'file not found {path}')
            logger.info(f'get_combine_layers 204 {time.time() - t}')
            return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_combine_layers 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)

def _polygonal_parts(geom: BaseGeometry) -> Iterator[BaseGeometry]:
    if geom.is_empty:
        return
    if geom.geom_type in ('Polygon', 'MultiPolygon'):
        yield geom
    elif geom.geom_type == 'GeometryCollection':
        for part in geom.geoms:
            yield from _polygonal_parts(part)


@lru_cache(maxsize=128)
def _get_layer_contour_cached(layer_name: str, file_path: str, is_mbtile: bool, band: int = 1, file_mtime: float = 0.0):
    # file_mtime is intentionally part of the key to invalidate stale contours when source data changes.
    if is_mbtile:
        if not file_path or not os.path.exists(file_path):
            return {'layerName': layer_name, 'geometry': []}

        tile_unions = []
        grid_size = 0.00001  # Tile geometries use longitude/latitude degrees.
        uri = f'file:{file_path}?mode=ro'
        try:
            with sqlite3.connect(uri, uri=True) as conn:
                cursor = conn.cursor()
                max_zoom_level = cursor.execute("SELECT MAX(zoom_level) FROM tiles").fetchone()[0]
                if max_zoom_level is None:
                    return {'layerName': layer_name, 'geometry': []}
                cursor.execute("SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles WHERE zoom_level=?", (max_zoom_level,))
                for z, x, y_tms, tile_data in cursor:
                    if not tile_data:
                        continue
                    try:
                        pbf_data = gzip.decompress(bytes(tile_data))
                    except OSError:
                        pbf_data = bytes(tile_data)

                    # MBTiles rows are stored in TMS coordinates; convert to XYZ for geometry scaling.
                    y_xyz = (1 << z) - 1 - y_tms
                    try:
                        tile_df = pbf_to_geodataframe(pbf_data, x, y_xyz, z)
                    except Exception:
                        # Skip raster or malformed tiles; only vector features can form contours.
                        continue

                    if tile_df.empty:
                        continue
                    geoms = tile_df.geometry[~tile_df.geometry.isna() & ~tile_df.geometry.is_empty]
                    is_valid = geoms.is_valid
                    union_inputs = geoms[is_valid].tolist()
                    invalid_geoms = geoms[~is_valid]
                    if not invalid_geoms.empty:
                        for geom in invalid_geoms.make_valid():
                            # A polygon repair can also return lines or points from collapsed edges.
                            parts = list(_polygonal_parts(geom))
                            if not parts:
                                logger.warning('No polygonal parts after contour repair for layer %s, tile %s/%s/%s',
                                               layer_name, z, x, y_xyz)
                            union_inputs.extend(parts)
                    if union_inputs:
                        tile_unions.append(union_all(union_inputs, grid_size=grid_size))
        except sqlite3.Error:
            return {'layerName': layer_name, 'geometry': []}

        if not tile_unions:
            return {'layerName': layer_name, 'geometry': []}

        combined_geom = union_all(tile_unions, grid_size=grid_size)
        outline = combined_geom.boundary if not combined_geom.is_empty else combined_geom
        if outline.is_empty:
            return {'layerName': layer_name, 'geometry': []}

        return {'layerName': layer_name, 'geometry': [{'type': 'Feature', 'properties': {}, 'geometry': mapping(outline)}]}

    if not file_path or not os.path.exists(file_path):
        return {'layerName': layer_name, 'geometry': []}

    with rasterio.open(file_path) as src:
        if not _is_valid_band(src, band):
            return {'layerName': layer_name, 'geometry': []}
        contour_geojson = list(dataset_features(src, bidx=band, as_mask=True, precision=1, band=False, geographic=False))
        return {'layerName': layer_name, 'geometry': contour_geojson}


def get_layer_contour(layer: m.LayerMetadata, band: int = 1):
    file_path = layer.file_path
    file_mtime = os.path.getmtime(file_path) if file_path and os.path.exists(file_path) else 0.0
    return _get_layer_contour_cached(layer.layer_name, file_path, layer.is_mbtile, band, file_mtime)


def get_countour_for_models(db: Session, body: s.CountourBodyList, band: int = 1):
    t = time.time()
    layer_models = db.query(m.LayerMetadata).filter(m.LayerMetadata.layer_name.in_(body.layer_names)).all()
    if layer_models:
        result = Parallel(n_jobs=-1, prefer='threads')(delayed(get_layer_contour)(layer, band) for layer in layer_models)
        if result:
            logger.info(f'get_countour_for_models 200 {time.time() - t}')
            return ORJSONResponse(content=result)
        logger.info(f'get_countour_for_models 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_countour_for_models 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)


def get_quantiles_for_wkt(db: Session, layer_name: str, body: s.QuantileBody, native: bool, band: int = 1):
    t = time.time()
    layer_model = db.query(m.LayerMetadata).filter_by(layer_name=layer_name).first()
    if layer_model:
        quantiles = body.quantiles
        path = layer_model.file_path if not layer_model.is_mbtile else layer_model.data_path
        if os.path.exists(path) and body:
            geom = wkt.loads(body.geometry)
            with rasterio.open(path) as src:
                target_srs = src.crs.to_epsg()
            if geom.is_valid:
                geom = transform(Transformer.from_crs(body.srs if body.srs else "EPSG:4326", f"EPSG:{target_srs}", always_xy=True).transform, geom)
                if geom.is_valid:
                    overview_factor, overview_bin = get_overview_factor(geom.bounds, native, path)
                    with rasterio.open(path, overview_level=overview_factor) as src:
                        if not _is_valid_band(src, band):
                            return Response(content=f"invalid band {band}. available range: 1-{src.count}", status_code=status.HTTP_406_NOT_ACCEPTABLE)
                        try:
                            rst, _ = _extract_area_from_dataset(src, [geom], crop=True, is_rgb=layer_model.is_rgb, band=band)
                            if layer_model.is_rgb:
                                rst = _decode(rst)
                        except ValueError as e:
                            return Response(content=str(e), status_code=status.HTTP_406_NOT_ACCEPTABLE)
                    if rst.size != 0:
                        nodata = _get_nodata_for_band(src, band)
                        response = create_quantile_response(rst, nodata,
                                                            type=f'quantile wkt. Overview level: {overview_factor}, {overview_bin} scale',
                                                            layer_name=layer_model.layer_name,
                                                            quantiles=quantiles)
                        logger.info(f'get_stats_for_wkt 200 {time.time() - t}')
                        return response
            logger.info(f'classification_for_wkt 406 invalid geometry {time.time() - t}')
            return Response(content="invalid geometry", status_code=status.HTTP_406_NOT_ACCEPTABLE)
        logger.warning(f'file not found {path}')
        logger.info(f'get_stats_for_wkt 204 {time.time() - t}')
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    logger.info(f'get_stats_for_wkt 404 {time.time() - t}')
    return Response(status_code=status.HTTP_404_NOT_FOUND)
