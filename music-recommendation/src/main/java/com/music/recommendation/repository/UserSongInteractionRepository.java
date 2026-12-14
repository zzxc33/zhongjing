package com.music.recommendation.repository;

import com.music.recommendation.entity.UserSongInteraction;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.time.LocalDateTime;
import java.util.Collection;
import java.util.List;
import java.util.Optional;

public interface UserSongInteractionRepository extends JpaRepository<UserSongInteraction, Long> {

    /** 获取用户对某首歌的交互记录 */
    Optional<UserSongInteraction> findByUserIdAndSongId(Long userId, Long songId);

    /** 获取用户交互过的所有歌曲ID */
    @Query("SELECT u.songId FROM UserSongInteraction u WHERE u.userId = :userId")
    List<Long> findSongIdsByUserId(@Param("userId") Long userId);

    /** 获取用户交互过得所有歌曲（含详情） */
    List<UserSongInteraction> findByUserId(Long userId);

    /** 获取某首歌的所有交互记录 */
    List<UserSongInteraction> findBySongId(Long songId);

    /** 获取喜欢某首歌的所有用户ID（协同过滤用） */
    @Query("SELECT u.userId FROM UserSongInteraction u WHERE u.songId = :songId AND u.isLiked = true")
    List<Long> findUserIdsByLikedSongId(@Param("songId") Long songId);

    /** 获取与目标用户有相同歌曲交互的其他用户ID */
    @Query("SELECT DISTINCT u.userId FROM UserSongInteraction u WHERE u.songId IN " +
           "(SELECT u2.songId FROM UserSongInteraction u2 WHERE u2.userId = :userId) AND u.userId <> :userId")
    List<Long> findSimilarUserIds(@Param("userId") Long userId);

    /** 统计用户交互歌曲数量 */
    long countByUserId(Long userId);

    /** 统计用户总播放次数 */
    @Query("SELECT COALESCE(SUM(u.playCount), 0) FROM UserSongInteraction u WHERE u.userId = :userId")
    long sumPlayCountByUserId(@Param("userId") Long userId);

    /** 统计用户喜欢的歌曲数量 */
    long countByUserIdAndIsLikedTrue(Long userId);

    /** 获取用户喜欢的歌曲ID列表 */
    @Query("SELECT u.songId FROM UserSongInteraction u WHERE u.userId = :userId AND u.isLiked = true")
    List<Long> findLikedSongIdsByUserId(@Param("userId") Long userId);

    /** 获取用户喜欢的歌曲交互记录 */
    List<UserSongInteraction> findByUserIdAndIsLikedTrueOrderByLikedAtDesc(Long userId);

    /** 批量获取多个用户的交互记录（替代逐用户循环查询，解决 N+1） */
    @Query("SELECT u FROM UserSongInteraction u WHERE u.userId IN :userIds")
    List<UserSongInteraction> findByUserIdIn(@Param("userIds") Collection<Long> userIds);

    /** 批量获取多首歌曲的交互记录 */
    @Query("SELECT u FROM UserSongInteraction u WHERE u.songId IN :songIds")
    List<UserSongInteraction> findBySongIdIn(@Param("songIds") Collection<Long> songIds);

    /**
     * 按主键批量删除交互记录（评估时临时移除测试集用）
     * clearAutomatically = true 确保删除后同一事务内的后续查询看不到旧实体
     */
    @Modifying(clearAutomatically = true, flushAutomatically = true)
    @Query("DELETE FROM UserSongInteraction u WHERE u.id IN :ids")
    int deleteByIdIn(@Param("ids") Collection<Long> ids);

    /** 精确计算喜欢/交互过某首歌的独立用户数（物品协同过滤算余弦相似度用） */
    @Query("SELECT COUNT(DISTINCT u.userId) FROM UserSongInteraction u WHERE u.songId = :songId")
    long countDistinctUsersBySongId(@Param("songId") Long songId);

    /** 批量计算多首歌的独立用户数（避免循环内 N+1） */
    @Query("SELECT u.songId, COUNT(DISTINCT u.userId) FROM UserSongInteraction u WHERE u.songId IN :songIds GROUP BY u.songId")
    List<Object[]> countDistinctUsersBySongIds(@Param("songIds") Collection<Long> songIds);

    /** 获取用户最近一次交互时间（lastPlayedAt 或 likedAt 的较大值） */
    @Query("SELECT MAX(GREATEST(COALESCE(u.lastPlayedAt, u.createdAt), COALESCE(u.likedAt, u.createdAt))) " +
           "FROM UserSongInteraction u WHERE u.userId = :userId")
    Optional<java.time.LocalDateTime> findLastInteractionTime(@Param("userId") Long userId);

    /**
     * ALS 模型指纹：交互总数 + 点赞数 + 最近一次交互时间。
     * 任意一项变化都说明用户-歌曲矩阵可能变了，模型需要重训。
     * 返回 [count, likedCount, maxInteractionTime]
     */
    @Query(value = "SELECT COUNT(*), " +
                   "COALESCE(SUM(CASE WHEN is_liked = 1 THEN 1 ELSE 0 END), 0), " +
                   "MAX(GREATEST(COALESCE(last_played_at, created_at), COALESCE(liked_at, created_at))) " +
                   "FROM user_song_interactions", nativeQuery = true)
    Object[] fetchModelFingerprint();

    /**
     * 原子递增用户-歌曲交互的播放计数，同时更新 last_played_at
     * 解决多用户并发播放同一首歌时的丢更新问题
     */
    @Modifying(clearAutomatically = true)
    @Query(value = "UPDATE user_song_interactions " +
                   "SET play_count = play_count + 1, last_played_at = :now " +
                   "WHERE user_id = :userId AND song_id = :songId", nativeQuery = true)
    int incrementPlayCountAndTime(@Param("userId") Long userId,
                                  @Param("songId") Long songId,
                                  @Param("now") LocalDateTime now);
}